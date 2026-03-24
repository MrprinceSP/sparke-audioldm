"""
AudioLDM Scheduler for diffusion process.
Wrapper around DDIM scheduler adapted for AudioLDM's audio generation.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple, Union, Any
import numpy as np
import logging

try:
    from diffusers import DDIMScheduler
except ImportError:
    DDIMScheduler = None
    logger = logging.getLogger(__name__)
    logger.warning("diffusers not installed. Please install with: pip install diffusers")

from ..settings import *


class AudioLDMScheduler:
    """
    AudioLDM Scheduler for controlling the diffusion process.
    Adapted DDIM scheduler with audio-specific optimizations.
    """

    def __init__(
        self,
        num_train_timesteps: int = 1000,
        beta_start: float = 0.0001,
        beta_end: float = 0.02,
        beta_schedule: str = "scaled_linear",
        trained_betas: Optional[np.ndarray] = None,
        clip_sample: bool = True,
        set_alpha_to_one: bool = True,
        steps_offset: int = 1,
        prediction_type: str = "epsilon",
        thresholding: bool = False,
        dynamic_thresholding_ratio: float = 0.995,
        clip_sample_range: float = 1.0,
        sample_max_value: float = 1.0,
        timestep_spacing: str = "leading",
        rescale_betas_zero_snr: bool = False,
    ):
        if DDIMScheduler is None:
            raise ImportError(
                "diffusers is required for AudioLDMScheduler. "
                "Install with: pip install diffusers"
            )

        # Create DDIM scheduler with AudioLDM parameters
        self.scheduler = DDIMScheduler(
            num_train_timesteps=num_train_timesteps,
            beta_start=beta_start,
            beta_end=beta_end,
            beta_schedule=beta_schedule,
            trained_betas=trained_betas,
            clip_sample=clip_sample,
            set_alpha_to_one=set_alpha_to_one,
            steps_offset=steps_offset,
            prediction_type=prediction_type,
            thresholding=thresholding,
            dynamic_thresholding_ratio=dynamic_thresholding_ratio,
            clip_sample_range=clip_sample_range,
            sample_max_value=sample_max_value,
            timestep_spacing=timestep_spacing,
            rescale_betas_zero_snr=rescale_betas_zero_snr,
        )

        # Audio-specific parameters
        self.num_inference_steps = 50  # Default inference steps for AudioLDM

    def set_timesteps(
        self,
        num_inference_steps: int = None,
        device: Union[str, torch.device] = "cpu",
    ) -> torch.Tensor:
        """
        Set the timesteps for the diffusion process.

        Args:
            num_inference_steps: Number of inference steps
            device: Device for timesteps

        Returns:
            Timesteps tensor
        """
        if num_inference_steps is None:
            num_inference_steps = self.num_inference_steps

        self.scheduler.set_timesteps(num_inference_steps, device=device)
        return self.scheduler.timesteps

    def step(
        self,
        model_output: torch.Tensor,
        timestep: int,
        sample: torch.Tensor,
        eta: float = 0.0,
        use_clipped_model_output: bool = False,
        generator: Optional[torch.Generator] = None,
        variance_noise: Optional[torch.Tensor] = None,
        return_dict: bool = True,
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Perform one step of the diffusion process.

        Args:
            model_output: Model prediction (noise or x0)
            timestep: Current timestep
            sample: Current sample
            eta: DDIM eta parameter (0.0 for deterministic, 1.0 for stochastic)
            use_clipped_model_output: Whether to clip model output
            generator: Random number generator
            variance_noise: Pre-computed variance noise
            return_dict: Whether to return dict

        Returns:
            Next sample in diffusion process
        """
        return self.scheduler.step(
            model_output=model_output,
            timestep=timestep,
            sample=sample,
            eta=eta,
            use_clipped_model_output=use_clipped_model_output,
            generator=generator,
            variance_noise=variance_noise,
            return_dict=return_dict,
        )

    def add_noise(
        self,
        original_samples: torch.Tensor,
        noise: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        """
        Add noise to samples according to the diffusion process.

        Args:
            original_samples: Clean samples
            noise: Noise to add
            timesteps: Timesteps for noise addition

        Returns:
            Noisy samples
        """
        return self.scheduler.add_noise(original_samples, noise, timesteps)

    def get_velocity(
        self,
        sample: torch.Tensor,
        noise: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        """
        Get velocity for flow-matching (if supported).

        Args:
            sample: Current sample
            noise: Noise prediction
            timesteps: Current timesteps

        Returns:
            Velocity
        """
        # For DDIM, velocity is approximated as noise
        return noise

    @property
    def timesteps(self) -> torch.Tensor:
        """Get current timesteps."""
        return self.scheduler.timesteps

    @property
    def init_noise_sigma(self) -> float:
        """Get initial noise sigma."""
        return self.scheduler.init_noise_sigma

    @property
    def config(self) -> Dict[str, Any]:
        """Get scheduler configuration."""
        return {
            "num_train_timesteps": self.scheduler.num_train_timesteps,
            "beta_start": self.scheduler.beta_start,
            "beta_end": self.scheduler.beta_end,
            "beta_schedule": self.scheduler.beta_schedule,
            "prediction_type": self.scheduler.prediction_type,
            "num_inference_steps": self.num_inference_steps,
        }

    def scale_model_input(
        self,
        sample: torch.Tensor,
        timestep: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Scale model input for UNet (if needed).

        Args:
            sample: Input sample
            timestep: Current timestep

        Returns:
            Scaled sample
        """
        return self.scheduler.scale_model_input(sample, timestep)

    def get_scalings_for_boundary_condition_discrete(self, timestep):
        """
        Get scalings for boundary condition (for EDM-style training).

        Args:
            timestep: Current timestep

        Returns:
            Sigma and sigma_data scalings
        """
        return self.scheduler.get_scalings_for_boundary_condition_discrete(timestep)

    def save_pretrained(self, save_directory: str) -> None:
        """
        Save the scheduler configuration.

        Args:
            save_directory: Directory to save configuration
        """
        import os
        os.makedirs(save_directory, exist_ok=True)

        # Save scheduler config
        self.scheduler.save_pretrained(save_directory)

        # Save additional config
        import json
        config = {
            "num_inference_steps": self.num_inference_steps,
        }
        with open(os.path.join(save_directory, "scheduler_config.json"), "w") as f:
            json.dump(config, f, indent=2)

    @classmethod
    def from_pretrained(cls, model_path: str, **kwargs) -> "AudioLDMScheduler":
        """
        Load scheduler from pretrained configuration.

        Args:
            model_path: Path to pretrained scheduler
            **kwargs: Additional arguments

        Returns:
            Loaded AudioLDMScheduler
        """
        import os
        import json

        # Load base scheduler
        scheduler = DDIMScheduler.from_pretrained(model_path)

        # Load additional config
        config_path = os.path.join(model_path, "scheduler_config.json")
        if os.path.exists(config_path):
            with open(config_path, "r") as f:
                config = json.load(f)
        else:
            config = {}

        # Create AudioLDM scheduler
        audio_scheduler = cls()
        audio_scheduler.scheduler = scheduler
        audio_scheduler.num_inference_steps = config.get("num_inference_steps", 50)

        return audio_scheduler

    def __repr__(self) -> str:
        return f"AudioLDMScheduler(num_train_timesteps={self.scheduler.num_train_timesteps}, prediction_type='{self.scheduler.prediction_type}')"
