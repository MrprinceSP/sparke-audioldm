"""
SPARKE Guided AudioLDM Pipeline.
Implements diversity-guided audio generation using AudioLDM with RKE guidance.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Union, Any
from dataclasses import dataclass
from transformers import CLIPTokenizer
from diffusers import AudioLDMPipeline, DDIMScheduler
from diffusers.utils import BaseOutput
from diffusers.pipelines.pipeline_utils import DiffusionPipeline
import numpy as np
import logging

from ..models import CLAPTextEncoder, AudioLDMVAE, AudioLDMDiffusionUNet
from ..schedulers import AudioLDMScheduler
from ..utils.audio_utils import (
    load_audio, save_audio, compute_mel_spectrogram,
    audio_to_latent, latent_to_audio, normalize_audio
)
from ..utils.rke_guidance_utils import AudioRKEDiversityGuidance
from ..settings import *


logger = logging.getLogger(__name__)


@dataclass
class SPARKEAudioLDMOutput(BaseOutput):
    """
    Output class for SPARKE AudioLDM pipeline.
    """
    audio: torch.Tensor
    diversity_score: float
    guidance_metrics: Dict[str, Any]


class SPARKEGuidedAudioLDMPipeline(DiffusionPipeline):
    """
    SPARKE-guided AudioLDM pipeline for diversity-controlled audio generation.

    This pipeline extends AudioLDM with Relative Kernel Entropy (RKE) guidance
    to control the diversity of generated audio samples.
    """

    def __init__(
        self,
        text_encoder: CLAPTextEncoder,
        vae: AudioLDMVAE,
        unet: AudioLDMDiffusionUNet,
        scheduler: AudioLDMScheduler,
        tokenizer: CLIPTokenizer,
        rke_guidance: AudioRKEDiversityGuidance,
    ):
        super().__init__()

        # Register all components so `pipeline.to()` and other utilities work correctly
        self.register_modules(
            text_encoder=text_encoder,
            vae=vae,
            unet=unet,
            scheduler=scheduler,
            tokenizer=tokenizer,
            rke_guidance=rke_guidance,
        )

        self.rke_guidance = rke_guidance

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str,
        rke_guidance_config: Optional[Dict[str, Any]] = None,
        **kwargs
    ):
        """
        Load pipeline from pretrained AudioLDM model.

        Args:
            pretrained_model_name_or_path: Path to pretrained model
            rke_guidance_config: Configuration for RKE guidance
            **kwargs: Additional arguments
        """
        # Load base AudioLDM pipeline
        base_pipeline = AudioLDMPipeline.from_pretrained(
            pretrained_model_name_or_path,
            **kwargs
        )

        # Create RKE guidance
        if rke_guidance_config is None:
            rke_guidance_config = {
                "guidance_scale": 1.0,
                "diversity_weight": 0.1,
                "temporal_weight": 0.3,
                "spectral_weight": 0.7,
            }

        rke_guidance = AudioRKEDiversityGuidance(**rke_guidance_config)

        # Create SPARKE pipeline
        pipeline = cls(
            text_encoder=base_pipeline.text_encoder,
            vae=base_pipeline.vae,
            unet=base_pipeline.unet,
            scheduler=base_pipeline.scheduler,
            tokenizer=base_pipeline.tokenizer,
            rke_guidance=rke_guidance,
        )

        return pipeline

    def encode_text(
        self,
        text: Union[str, List[str]],
        device: str = "cuda",
    ) -> torch.Tensor:
        """
        Encode text prompts using CLAP text encoder.

        Args:
            text: Text prompt(s)
            device: Device to run encoding on

        Returns:
            Text embeddings
        """
        if isinstance(text, str):
            text = [text]

        # Tokenize text
        text_inputs = self.tokenizer(
            text,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )

        # Move to device
        text_inputs = {k: v.to(device) for k, v in text_inputs.items()}

        # Encode text
        with torch.no_grad():
            text_embeddings = self.text_encoder(**text_inputs)

        return text_embeddings

    def prepare_latents(
        self,
        batch_size: int,
        num_channels: int,
        height: int,
        width: int,
        dtype: torch.dtype,
        device: str,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """
        Prepare initial latents for diffusion.

        Args:
            batch_size: Batch size
            num_channels: Number of channels
            height: Height dimension
            width: Width dimension
            dtype: Data type
            device: Device
            generator: Random number generator

        Returns:
            Initial latents
        """
        shape = (batch_size, num_channels, height, width)

        if isinstance(generator, list) and len(generator) != batch_size:
            raise ValueError(
                f"You have passed a list of generators of length {len(generator)}, but requested an effective batch"
                f" size of {batch_size}. Make sure the batch size matches the length of the generators."
            )

        latents = torch.randn(shape, generator=generator, device=device, dtype=dtype)

        # Scale latents by scheduler
        latents = latents * self.scheduler.init_noise_sigma

        return latents

    def get_timesteps(
        self,
        num_inference_steps: int,
        strength: float,
        device: str,
    ) -> torch.Tensor:
        """
        Get timesteps for diffusion process.

        Args:
            num_inference_steps: Number of inference steps
            strength: Strength parameter
            device: Device

        Returns:
            Timesteps tensor
        """
        # Get the original timestep schedule
        init_timestep = min(int(num_inference_steps * strength), num_inference_steps)

        t_start = max(num_inference_steps - init_timestep, 0)
        timesteps = self.scheduler.timesteps[t_start * self.scheduler.order :]

        return timesteps.to(device)

    @torch.no_grad()
    def __call__(
        self,
        prompt: Union[str, List[str]] = None,
        audio_length_in_s: float = 10.0,
        num_inference_steps: int = 200,
        guidance_scale: float = 2.5,
        diversity_guidance_scale: float = 1.0,
        num_waveforms_per_prompt: int = 1,
        eta: float = 0.0,
        generator: Optional[torch.Generator] = None,
        latents: Optional[torch.Tensor] = None,
        prompt_embeds: Optional[torch.Tensor] = None,
        output_type: str = "np",
        return_dict: bool = True,
        callback: Optional[Any] = None,
        callback_steps: int = 1,
        cross_attention_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Union[SPARKEAudioLDMOutput, Tuple]:
        """
        Generate audio with SPARKE diversity guidance.

        Args:
            prompt: Text prompt(s) for audio generation
            audio_length_in_s: Length of generated audio in seconds
            num_inference_steps: Number of diffusion steps
            guidance_scale: Classifier-free guidance scale
            diversity_guidance_scale: SPARKE diversity guidance scale
            num_waveforms_per_prompt: Number of waveforms per prompt
            eta: DDIM eta parameter
            generator: Random number generator
            latents: Pre-computed latents
            prompt_embeds: Pre-computed prompt embeddings
            output_type: Output type ("np" or "pt")
            return_dict: Whether to return dict or tuple
            callback: Callback function
            callback_steps: Callback steps
            cross_attention_kwargs: Cross-attention kwargs

        Returns:
            Generated audio and diversity metrics
        """
        # 0. Validate inputs
        if prompt is not None and prompt_embeds is not None:
            raise ValueError(
                "Cannot forward both `prompt` and `prompt_embeds`. Please make sure to"
                " only forward one of the two."
            )

        # 1. Define call parameters
        if prompt is not None:
            batch_size = len(prompt) if isinstance(prompt, list) else 1
        else:
            batch_size = prompt_embeds.shape[0]

        device = self._execution_device
        do_classifier_free_guidance = guidance_scale > 1.0
        do_diversity_guidance = diversity_guidance_scale > 0.0

        # 2. Encode input prompt
        if prompt_embeds is None:
            prompt_embeds = self.encode_text(prompt, device=device)
            # If encode_text returns a dict, extract the tensor
            if isinstance(prompt_embeds, dict) and "text_embeddings" in prompt_embeds:
                prompt_embeds = prompt_embeds["text_embeddings"]
            # If encode_text returns a Hugging Face model output, extract the tensor
            elif hasattr(prompt_embeds, "text_embeds"):
                prompt_embeds = prompt_embeds.text_embeds

        # 3. Prepare timesteps
        self.scheduler.set_timesteps(num_inference_steps, device=device)
        timesteps = self.scheduler.timesteps

        # 4. Prepare latent variables

        # Use explicit values from settings instead of missing VAE config attributes
        from audioldm_sparke.settings import SAMPLE_RATE, HOP_LENGTH, N_MELS
        num_channels_latents = self.unet.config.in_channels
        latents_shape = (
            batch_size * num_waveforms_per_prompt,
            num_channels_latents,
            int(audio_length_in_s * SAMPLE_RATE / HOP_LENGTH),
            N_MELS,
        )

        if latents is None:
            latents = self.prepare_latents(
                *latents_shape,
                dtype=torch.float32,
                device=device,
                generator=generator,
            )
        else:
            if latents.shape != latents_shape:
                raise ValueError(f"Unexpected latents shape, got {latents.shape}, expected {latents_shape}")
            latents = latents.to(device).to(torch.float32)

        # Ensure prompt_embeds is float32 for UNet compatibility
        prompt_embeds = prompt_embeds.to(torch.float32)

        # 5. Prepare guidance
        if do_classifier_free_guidance:
            # Duplicate prompt embeddings for unconditional guidance
            prompt_embeds = torch.cat([torch.zeros_like(prompt_embeds), prompt_embeds])

        # 6. Denoising loop
        diversity_scores = []
        guidance_metrics = []

        for i, t in enumerate(self.progress_bar(timesteps)):
            # Expand latents for classifier-free guidance
            if do_classifier_free_guidance:
                latent_model_input = torch.cat([latents] * 2)
            else:
                latent_model_input = latents

            # Predict noise
            # Only pass class_labels if num_class_embeds > 0
            # Always pass class_labels as a 1D tensor of zeros (long)
            class_labels = torch.zeros(latent_model_input.shape[0], dtype=torch.long, device=latent_model_input.device)
            noise_pred = self.unet(
                latent_model_input,
                t,
                encoder_hidden_states=prompt_embeds,
                class_labels=class_labels,
                cross_attention_kwargs=cross_attention_kwargs,
            ).sample
    @staticmethod
    def _check_model_file_exists(model_path, required_file):
        import os
        if os.path.isdir(model_path):
            file_path = os.path.join(model_path, required_file)
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"Required model file '{required_file}' not found in directory '{model_path}'. Please download it from the official source or HuggingFace and place it in this directory.")
        # If model_path is a HuggingFace model id, skip check (handled by diffusers)


            # Perform guidance
            if do_classifier_free_guidance:
                noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)

            # Apply SPARKE diversity guidance
            if do_diversity_guidance:
                noise_pred = self.rke_guidance.apply_diversity_guidance(
                    latents, noise_pred, t, batch_size * num_waveforms_per_prompt
                )

                # Track diversity metrics
                current_diversity = self.rke_guidance.compute_audio_diversity_score(
                    latents, batch_size * num_waveforms_per_prompt
                )
                diversity_scores.append(current_diversity)

                # Store guidance metrics
                step_metrics = {
                    "step": i,
                    "timestep": t.item(),
                    "diversity_score": current_diversity,
                    "guidance_scale": diversity_guidance_scale,
                }
                guidance_metrics.append(step_metrics)

            # Compute previous noisy sample
            latents = self.scheduler.step(
                noise_pred, t, latents, eta=eta, generator=generator
            ).prev_sample

            # Call callback
            if callback is not None and i % callback_steps == 0:
                callback(i, t, latents)

        # 7. Post-processing
        if output_type == "latent":
            audio = latents
        else:
            # Decode latents to audio
            audio = self.vae.decode(latents / self.vae.config.scaling_factor).sample

            # Convert to numpy if requested
            if output_type == "np":
                audio = audio.cpu().numpy()

        # 8. Compute final diversity score
        final_diversity = diversity_scores[-1] if diversity_scores else 0.0

        if not return_dict:
            return (audio, final_diversity, guidance_metrics)

        return SPARKEAudioLDMOutput(
            audio=audio,
            diversity_score=final_diversity,
            guidance_metrics=guidance_metrics,
        )

    def generate_with_diversity_control(
        self,
        prompt: Union[str, List[str]],
        target_diversity: float = 1.0,
        max_iterations: int = 5,
        diversity_tolerance: float = 0.1,
        **generation_kwargs
    ) -> SPARKEAudioLDMOutput:
        """
        Generate audio with iterative diversity control.

        Args:
            prompt: Text prompt(s)
            target_diversity: Target diversity score
            max_iterations: Maximum refinement iterations
            diversity_tolerance: Tolerance for diversity matching
            **generation_kwargs: Additional generation arguments

        Returns:
            Generated audio with controlled diversity
        """
        best_result = None
        best_diversity_diff = float('inf')

        for iteration in range(max_iterations):
            # Adjust diversity guidance scale based on iteration
            diversity_scale = 1.0 + (iteration * 0.5)

            # Generate audio
            result = self(
                prompt=prompt,
                diversity_guidance_scale=diversity_scale,
                **generation_kwargs
            )

            # Check diversity difference
            diversity_diff = abs(result.diversity_score - target_diversity)

            if diversity_diff < best_diversity_diff:
                best_result = result
                best_diversity_diff = diversity_diff

            # Check if we achieved target diversity
            if diversity_diff <= diversity_tolerance:
                break

        return best_result

    def compute_diversity_analysis(
        self,
        audio: torch.Tensor,
        batch_size: int,
    ) -> Dict[str, Any]:
        """
        Compute comprehensive diversity analysis of generated audio.

        Args:
            audio: Generated audio tensor
            batch_size: Batch size

        Returns:
            Diversity analysis metrics
        """
        # Convert to latents for analysis
        latents = audio_to_latent(audio, self.vae)

        # Compute diversity metrics
        diversity_score = self.rke_guidance.compute_audio_diversity_score(
            latents, batch_size
        )

        # Compute temporal and spectral diversity
        temporal_diversity = self.rke_guidance.compute_temporal_diversity(latents)
        spectral_diversity = self.rke_guidance.compute_spectral_diversity(latents)

        analysis = {
            "overall_diversity": diversity_score,
            "temporal_diversity": {
                "mean": temporal_diversity.mean().item(),
                "std": temporal_diversity.std().item(),
                "min": temporal_diversity.min().item(),
                "max": temporal_diversity.max().item(),
            },
            "spectral_diversity": {
                "mean": spectral_diversity.mean().item(),
                "std": spectral_diversity.std().item(),
                "min": spectral_diversity.min().item(),
                "max": spectral_diversity.max().item(),
            },
        }

        return analysis
