"""
AudioLDM VAE (Variational Autoencoder) for audio compression.
Wrapper around AudioLDM's VAE components for latent space operations.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Union, Any
import numpy as np
import logging

try:
    from diffusers import AutoencoderKL
except ImportError:
    AutoencoderKL = None
    logger = logging.getLogger(__name__)
    logger.warning("diffusers not installed. Please install with: pip install diffusers")

from ..settings import *


class AudioLDMVAE(nn.Module):
    """
    AudioLDM VAE for audio compression and decompression.
    Handles conversion between audio waveforms and latent representations.
    """

    def __init__(
        self,
        model_path: str = VAE_MODEL_PATH,
        sampling_rate: int = SAMPLE_RATE,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ):
        super().__init__()

        if AutoencoderKL is None:
            raise ImportError(
                "diffusers is required for AudioLDMVAE. "
                "Install with: pip install diffusers"
            )

        self.device = device
        self.sampling_rate = sampling_rate


        # Check for required model file if local path
        from ..pipelines.sparke_guided_audioldm_pipeline import SPARKEGuidedAudioLDMPipeline
        SPARKEGuidedAudioLDMPipeline._check_model_file_exists(model_path, "diffusion_pytorch_model.safetensors")

        # Load pretrained VAE from AudioLDM
        self.vae = AutoencoderKL.from_pretrained(model_path)
        self.vae.to(device)
        self.vae.eval()

        # VAE configuration
        self.config = self.vae.config

        # Scaling factor for latents (from AudioLDM training)
        self.scaling_factor = 0.18215

        # Audio processing parameters
        self.hop_length = 256  # STFT hop length
        self.num_frequency_bins = 512  # Number of frequency bins in mel-spectrogram

    def encode(
        self,
        audio: torch.Tensor,
        return_dict: bool = True,
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Encode audio waveform to latent space.

        Args:
            audio: Audio tensor (batch_size, channels, time)
            return_dict: Whether to return dict or tensor

        Returns:
            Latent representation
        """
        # Ensure audio is on correct device
        audio = audio.to(self.device)

        # Encode to latent space
        with torch.no_grad():
            latents = self.vae.encode(audio).latent_dist.sample()

        # Scale latents
        latents = latents * self.scaling_factor

        if return_dict:
            return {
                "latents": latents,
                "sample": latents,  # For compatibility
            }
        else:
            return latents

    def decode(
        self,
        latents: torch.Tensor,
        return_dict: bool = True,
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Decode latent representation to audio waveform.

        Args:
            latents: Latent tensor (batch_size, channels, height, width)
            return_dict: Whether to return dict or tensor

        Returns:
            Decoded audio
        """
        # Ensure latents are on correct device
        latents = latents.to(self.device)

        # Scale latents back
        latents = latents / self.scaling_factor

        # Decode from latent space
        with torch.no_grad():
            audio = self.vae.decode(latents).sample

        if return_dict:
            return {
                "sample": audio,
            }
        else:
            return audio

    def forward(
        self,
        audio: Optional[torch.Tensor] = None,
        latents: Optional[torch.Tensor] = None,
        **kwargs
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass for VAE operations.

        Args:
            audio: Input audio for encoding
            latents: Input latents for decoding
            **kwargs: Additional arguments

        Returns:
            VAE output
        """
        if audio is not None:
            return self.encode(audio, return_dict=True)
        elif latents is not None:
            return self.decode(latents, return_dict=True)
        else:
            raise ValueError("Either audio or latents must be provided")

    def get_latent_shape(
        self,
        audio_length_seconds: float,
    ) -> Tuple[int, int, int, int]:
        """
        Get the shape of latents for a given audio length.

        Args:
            audio_length_seconds: Audio length in seconds

        Returns:
            Latent shape (channels, height, width)
        """
        # Calculate time dimension in samples
        time_samples = int(audio_length_seconds * self.sampling_rate)

        # Calculate mel-spectrogram dimensions
        n_frames = (time_samples // self.hop_length) + 1

        # VAE downsampling factors (typically 2x2 for each level)
        # AudioLDM VAE typically has 4 downsampling layers
        height = n_frames // 16  # Approximate downsampling
        width = self.num_frequency_bins // 16

        return (self.config.latent_channels, height, width)

    def reconstruct_audio(
        self,
        audio: torch.Tensor,
        return_loss: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Reconstruct audio through encode-decode cycle.

        Args:
            audio: Input audio
            return_loss: Whether to return reconstruction loss

        Returns:
            Reconstructed audio (and loss if requested)
        """
        # Encode
        latents = self.encode(audio, return_dict=False)

        # Decode
        reconstructed = self.decode(latents, return_dict=False)

        if return_loss:
            # Compute reconstruction loss (L2)
            loss = F.mse_loss(reconstructed, audio)
            return reconstructed, loss
        else:
            return reconstructed

    def compute_reconstruction_quality(
        self,
        original_audio: torch.Tensor,
        reconstructed_audio: torch.Tensor,
    ) -> Dict[str, float]:
        """
        Compute reconstruction quality metrics.

        Args:
            original_audio: Original audio
            reconstructed_audio: Reconstructed audio

        Returns:
            Quality metrics
        """
        # Ensure same device
        original_audio = original_audio.to(self.device)
        reconstructed_audio = reconstructed_audio.to(self.device)

        metrics = {}

        # MSE loss
        metrics['mse'] = F.mse_loss(reconstructed_audio, original_audio).item()

        # L1 loss
        metrics['mae'] = F.l1_loss(reconstructed_audio, original_audio).item()

        # SNR (Signal-to-Noise Ratio)
        signal_power = torch.mean(original_audio ** 2)
        noise_power = torch.mean((original_audio - reconstructed_audio) ** 2)
        metrics['snr'] = 10 * torch.log10(signal_power / (noise_power + 1e-8)).item()

        # PESQ-like metric (simplified)
        # Correlation coefficient
        correlation = torch.corrcoef(
            original_audio.flatten(),
            reconstructed_audio.flatten()
        )[0, 1].item()
        metrics['correlation'] = correlation

        return metrics

    def interpolate_latents(
        self,
        latent1: torch.Tensor,
        latent2: torch.Tensor,
        alpha: float = 0.5,
    ) -> torch.Tensor:
        """
        Interpolate between two latent representations.

        Args:
            latent1: First latent
            latent2: Second latent
            alpha: Interpolation factor (0.0 = latent1, 1.0 = latent2)

        Returns:
            Interpolated latent
        """
        return (1 - alpha) * latent1 + alpha * latent2

    def generate_latent_noise(
        self,
        batch_size: int,
        audio_length_seconds: float,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """
        Generate random latent noise for diffusion.

        Args:
            batch_size: Batch size
            audio_length_seconds: Audio length in seconds
            generator: Random number generator

        Returns:
            Random latent noise
        """
        latent_shape = self.get_latent_shape(audio_length_seconds)
        full_shape = (batch_size,) + latent_shape

        noise = torch.randn(
            full_shape,
            generator=generator,
            device=self.device,
            dtype=torch.float32
        )

        return noise

    @property
    def latent_channels(self) -> int:
        """Get number of latent channels."""
        return self.config.latent_channels

    def save_pretrained(self, save_directory: str) -> None:
        """
        Save the VAE model.

        Args:
            save_directory: Directory to save the model
        """
        import os
        os.makedirs(save_directory, exist_ok=True)

        # Save VAE
        self.vae.save_pretrained(save_directory)

        # Save configuration
        import json
        config = {
            "sampling_rate": self.sampling_rate,
            "hop_length": self.hop_length,
            "num_frequency_bins": self.num_frequency_bins,
            "scaling_factor": self.scaling_factor,
        }
        with open(os.path.join(save_directory, "vae_config.json"), "w") as f:
            json.dump(config, f, indent=2)

    @classmethod
    def from_pretrained(cls, model_path: str, **kwargs) -> "AudioLDMVAE":
        """
        Load VAE from pretrained weights.

        Args:
            model_path: Path to pretrained model
            **kwargs: Additional arguments

        Returns:
            Loaded AudioLDMVAE
        """
        import os
        import json

        # Load configuration
        config_path = os.path.join(model_path, "vae_config.json")
        if os.path.exists(config_path):
            with open(config_path, "r") as f:
                config = json.load(f)
        else:
            config = {}

        # Create model
        model = cls(**{**config, **kwargs})

        # Load VAE weights
        vae_path = os.path.join(model_path)
        model.vae = AutoencoderKL.from_pretrained(vae_path)

        return model
