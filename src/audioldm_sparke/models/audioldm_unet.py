"""
AudioLDM Diffusion UNet for denoising.
Wrapper around AudioLDM's UNet architecture for conditional audio generation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Union, Any
import logging

try:
    from diffusers import UNet2DConditionModel
except ImportError:
    UNet2DConditionModel = None
    logger = logging.getLogger(__name__)
    logger.warning("diffusers not installed. Please install with: pip install diffusers")

from ..settings import *


class AudioLDMDiffusionUNet(nn.Module):
    """
    AudioLDM Diffusion UNet for conditional audio generation.
    Handles denoising of latent audio representations.
    """

    def __init__(
        self,
        model_path: str = UNET_MODEL_PATH,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ):
        super().__init__()

        if UNet2DConditionModel is None:
            raise ImportError(
                "diffusers is required for AudioLDMDiffusionUNet. "
                "Install with: pip install diffusers"
            )

        self.device = device


        # Check for required model file if local path
        from ..pipelines.sparke_guided_audioldm_pipeline import SPARKEGuidedAudioLDMPipeline
        SPARKEGuidedAudioLDMPipeline._check_model_file_exists(model_path, "diffusion_pytorch_model.safetensors")

        # Load pretrained UNet from AudioLDM
        self.unet = UNet2DConditionModel.from_pretrained(model_path)
        self.unet.to(device)
        self.unet.eval()

        # UNet configuration
        self.config = self.unet.config

    def forward(
        self,
        sample: torch.Tensor,
        timestep: Union[torch.Tensor, float, int],
        encoder_hidden_states: torch.Tensor,
        class_labels: Optional[torch.Tensor] = None,
        timestep_cond: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        cross_attention_kwargs: Optional[Dict[str, Any]] = None,
        added_cond_kwargs: Optional[Dict[str, Any]] = None,
        down_block_additional_residuals: Optional[Tuple[torch.Tensor]] = None,
        mid_block_additional_residual: Optional[torch.Tensor] = None,
        down_intrablock_additional_residuals: Optional[Tuple[torch.Tensor]] = None,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        return_dict: bool = True,
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Forward pass through the UNet.

        Args:
            sample: Input latent sample
            timestep: Current timestep
            encoder_hidden_states: Text embeddings
            class_labels: Class labels (optional)
            timestep_cond: Timestep conditioning (optional)
            attention_mask: Attention mask (optional)
            cross_attention_kwargs: Cross-attention arguments
            added_cond_kwargs: Additional conditioning
            down_block_additional_residuals: Down block residuals
            mid_block_additional_residual: Mid block residual
            down_intrablock_additional_residuals: Intra-block residuals
            encoder_attention_mask: Encoder attention mask
            return_dict: Whether to return dict

        Returns:
            UNet output
        """
        # Ensure inputs are on correct device
        sample = sample.to(self.device)
        if isinstance(timestep, (int, float)):
            timestep = torch.tensor([timestep], device=self.device)
        elif isinstance(timestep, torch.Tensor):
            timestep = timestep.to(self.device)

        encoder_hidden_states = encoder_hidden_states.to(self.device)

        # Forward through UNet
        output = self.unet(
            sample=sample,
            timestep=timestep,
            encoder_hidden_states=encoder_hidden_states,
            class_labels=class_labels,
            timestep_cond=timestep_cond,
            attention_mask=attention_mask,
            cross_attention_kwargs=cross_attention_kwargs,
            added_cond_kwargs=added_cond_kwargs,
            down_block_additional_residuals=down_block_additional_residuals,
            mid_block_additional_residual=mid_block_additional_residual,
            down_intrablock_additional_residuals=down_intrablock_additional_residuals,
            encoder_attention_mask=encoder_attention_mask,
            return_dict=return_dict,
        )

        return output

    def get_attention_maps(
        self,
        sample: torch.Tensor,
        timestep: Union[torch.Tensor, float, int],
        encoder_hidden_states: torch.Tensor,
        layer_idx: int = -1,
    ) -> List[torch.Tensor]:
        """
        Extract attention maps from the UNet for analysis.

        Args:
            sample: Input latent sample
            timestep: Current timestep
            encoder_hidden_states: Text embeddings
            layer_idx: Which attention layer to extract (-1 for last)

        Returns:
            List of attention maps
        """
        # This would require hooking into the UNet's attention layers
        # For now, return empty list as placeholder
        return []

    def compute_feature_maps(
        self,
        sample: torch.Tensor,
        timestep: Union[torch.Tensor, float, int],
        encoder_hidden_states: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Extract intermediate feature maps from the UNet.

        Args:
            sample: Input latent sample
            timestep: Current timestep
            encoder_hidden_states: Text embeddings

        Returns:
            Dictionary of feature maps
        """
        # This would require modifying the UNet to return intermediate features
        # For now, return basic output
        output = self.forward(
            sample=sample,
            timestep=timestep,
            encoder_hidden_states=encoder_hidden_states,
            return_dict=True
        )

        return {
            "output": output.sample if hasattr(output, 'sample') else output,
        }

    def get_model_size(self) -> Dict[str, int]:
        """
        Get model size information.

        Returns:
            Dictionary with parameter counts
        """
        total_params = sum(p.numel() for p in self.unet.parameters())
        trainable_params = sum(p.numel() for p in self.unet.parameters() if p.requires_grad)

        return {
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "model_size_mb": total_params * 4 / (1024 * 1024),  # Rough estimate in MB
        }

    def enable_gradient_checkpointing(self) -> None:
        """Enable gradient checkpointing for memory efficiency."""
        self.unet.enable_gradient_checkpointing()

    def disable_gradient_checkpointing(self) -> None:
        """Disable gradient checkpointing."""
        self.unet.disable_gradient_checkpointing()

    @property
    def in_channels(self) -> int:
        """Get input channels."""
        return self.config.in_channels

    @property
    def out_channels(self) -> int:
        """Get output channels."""
        return self.config.out_channels

    def save_pretrained(self, save_directory: str) -> None:
        """
        Save the UNet model.

        Args:
            save_directory: Directory to save the model
        """
        import os
        os.makedirs(save_directory, exist_ok=True)

        # Save UNet
        self.unet.save_pretrained(save_directory)

    @classmethod
    def from_pretrained(cls, model_path: str, **kwargs) -> "AudioLDMDiffusionUNet":
        """
        Load UNet from pretrained weights.

        Args:
            model_path: Path to pretrained model
            **kwargs: Additional arguments

        Returns:
            Loaded AudioLDMDiffusionUNet
        """
        # Create model
        model = cls(**kwargs)

        # Load UNet weights
        model.unet = UNet2DConditionModel.from_pretrained(model_path)

        return model
