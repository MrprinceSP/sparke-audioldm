"""
RKE (Relative Kernel Entropy) guidance utilities for SPARKE AudioLDM.
Implements diversity guidance for audio generation using kernel entropy measures.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Union, Any
import numpy as np
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics.pairwise import rbf_kernel
import math
from ..settings import *


class RKEGuidance(nn.Module):
    """
    Relative Kernel Entropy guidance for AudioLDM.
    Measures diversity in latent audio space using kernel methods.
    """

    def __init__(
        self,
        kernel_type: str = "rbf",
        bandwidth: Optional[float] = None,
        normalize_latents: bool = True,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ):
        super().__init__()
        self.kernel_type = kernel_type
        self.bandwidth = bandwidth
        self.normalize_latents = normalize_latents
        self.device = device

    def compute_kernel_matrix(
        self,
        latents: torch.Tensor,
        kernel_type: Optional[str] = None,
        bandwidth: Optional[float] = None,
    ) -> torch.Tensor:
        """
        Compute kernel matrix for latent representations.

        Args:
            latents: Latent representations (batch_size, latent_dim)
            kernel_type: Type of kernel ('rbf', 'linear', 'polynomial')
            bandwidth: Kernel bandwidth (sigma for RBF)

        Returns:
            Kernel matrix (batch_size, batch_size)
        """
        kernel_type = kernel_type or self.kernel_type
        bandwidth = bandwidth or self.bandwidth

        batch_size = latents.shape[0]

        if kernel_type == "rbf":
            # RBF kernel: k(x,y) = exp(-||x-y||^2 / (2*sigma^2))
            if bandwidth is None:
                # Adaptive bandwidth based on median distance
                distances = torch.cdist(latents, latents)
                bandwidth = torch.median(distances[distances > 0]).item()

            # Compute pairwise distances
            distances = torch.cdist(latents, latents)
            kernel_matrix = torch.exp(-distances ** 2 / (2 * bandwidth ** 2))

        elif kernel_type == "linear":
            # Linear kernel: k(x,y) = x^T y
            kernel_matrix = torch.mm(latents, latents.t())

        elif kernel_type == "polynomial":
            # Polynomial kernel: k(x,y) = (x^T y + 1)^degree
            degree = 3  # Default polynomial degree
            dot_product = torch.mm(latents, latents.t())
            kernel_matrix = (dot_product + 1) ** degree

        else:
            raise ValueError(f"Unsupported kernel type: {kernel_type}")

        return kernel_matrix

    def compute_entropy(self, kernel_matrix: torch.Tensor) -> torch.Tensor:
        """
        Compute von Neumann entropy of kernel matrix.

        Args:
            kernel_matrix: Kernel matrix (batch_size, batch_size)

        Returns:
            Entropy value
        """
        # Normalize kernel matrix to get density matrix
        row_sums = kernel_matrix.sum(dim=1, keepdim=True)
        density_matrix = kernel_matrix / (row_sums + 1e-8)

        # Compute eigenvalues
        eigenvalues = torch.linalg.eigvals(density_matrix).real
        eigenvalues = torch.clamp(eigenvalues, min=1e-8)  # Avoid log(0)

        # Normalize eigenvalues to sum to 1
        eigenvalues = eigenvalues / eigenvalues.sum()

        # Compute entropy: H = -sum(p_i * log(p_i))
        entropy = -torch.sum(eigenvalues * torch.log(eigenvalues))

        return entropy

    def compute_relative_entropy(
        self,
        latents: torch.Tensor,
        reference_latents: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute relative kernel entropy between current and reference latents.

        Args:
            latents: Current latent representations
            reference_latents: Reference latent representations (optional)

        Returns:
            Relative entropy value
        """
        # Normalize latents if requested
        if self.normalize_latents:
            latents = F.normalize(latents, p=2, dim=-1)

        # Compute kernel matrix for current latents
        kernel_matrix = self.compute_kernel_matrix(latents)

        # Compute entropy of current distribution
        current_entropy = self.compute_entropy(kernel_matrix)

        if reference_latents is not None:
            # Normalize reference latents
            if self.normalize_latents:
                reference_latents = F.normalize(reference_latents, p=2, dim=-1)

            # Compute kernel matrix for reference latents
            ref_kernel_matrix = self.compute_kernel_matrix(reference_latents)
            ref_entropy = self.compute_entropy(ref_kernel_matrix)

            # Relative entropy: H_current - H_reference
            relative_entropy = current_entropy - ref_entropy
        else:
            # Use uniform distribution as reference
            batch_size = latents.shape[0]
            uniform_entropy = torch.log(torch.tensor(float(batch_size)))
            relative_entropy = current_entropy - uniform_entropy

        return relative_entropy

    def compute_diversity_gradient(
        self,
        latents: torch.Tensor,
        target_diversity: float = 1.0,
        scale: float = 1.0,
    ) -> torch.Tensor:
        """
        Compute gradient for diversity guidance.

        Args:
            latents: Current latent representations
            target_diversity: Target diversity level
            scale: Scaling factor for gradient

        Returns:
            Gradient tensor for guidance
        """
        latents = latents.detach().requires_grad_(True)

        # Compute relative entropy
        relative_entropy = self.compute_relative_entropy(latents)

        # Compute gradient w.r.t. latents
        relative_entropy.backward()

        gradient = latents.grad

        # Scale gradient
        if gradient is not None:
            gradient = gradient * scale

            # Normalize gradient
            gradient_norm = torch.norm(gradient, dim=-1, keepdim=True)
            gradient = gradient / (gradient_norm + 1e-8)

        return gradient


class AudioRKEDiversityGuidance:
    """
    Audio-specific RKE diversity guidance for SPARKE AudioLDM.
    Handles temporal and spectral aspects of audio latents.
    """

    def __init__(
        self,
        guidance_scale: float = 1.0,
        diversity_weight: float = 0.1,
        temporal_weight: float = 0.3,
        spectral_weight: float = 0.7,
        kernel_bandwidth: Optional[float] = None,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ):
        self.guidance_scale = guidance_scale
        self.diversity_weight = diversity_weight
        self.temporal_weight = temporal_weight
        self.spectral_weight = spectral_weight

        self.rke_guidance = RKEGuidance(
            kernel_type="rbf",
            bandwidth=kernel_bandwidth,
            device=device
        )

        self.device = device

    def compute_audio_diversity_score(
        self,
        latents: torch.Tensor,
        batch_size: int,
    ) -> float:
        """
        Compute diversity score for audio latents.

        Args:
            latents: Audio latents (batch_size, channels, time, freq)
            batch_size: Number of samples in batch

        Returns:
            Diversity score
        """
        # Flatten spatial dimensions for diversity computation
        latent_flat = latents.view(batch_size, -1)  # (batch_size, latent_dim)

        # Compute relative kernel entropy
        diversity_score = self.rke_guidance.compute_relative_entropy(latent_flat)

        return diversity_score.item()

    def apply_diversity_guidance(
        self,
        latents: torch.Tensor,
        noise_pred: torch.Tensor,
        timesteps: torch.Tensor,
        batch_size: int,
    ) -> torch.Tensor:
        """
        Apply diversity guidance to noise prediction.

        Args:
            latents: Current latents
            noise_pred: Original noise prediction
            timesteps: Current timesteps
            batch_size: Batch size

        Returns:
            Guided noise prediction
        """
        # Compute diversity gradient
        diversity_grad = self.rke_guidance.compute_diversity_gradient(
            latents.view(batch_size, -1),
            scale=self.diversity_weight
        )

        # Reshape gradient to match latent dimensions
        diversity_grad = diversity_grad.view_as(latents)

        # Apply temporal and spectral weighting
        if latents.dim() == 4:  # (batch, channels, time, freq)
            # Temporal diversity (along time dimension)
            temporal_diversity = torch.mean(diversity_grad, dim=-1, keepdim=True)
            temporal_guidance = temporal_diversity * self.temporal_weight

            # Spectral diversity (along frequency dimension)
            spectral_diversity = torch.mean(diversity_grad, dim=-2, keepdim=True)
            spectral_guidance = spectral_diversity * self.spectral_weight

            # Combine guidance
            total_guidance = temporal_guidance + spectral_guidance
        else:
            total_guidance = diversity_grad

        # Apply guidance to noise prediction
        guided_noise_pred = noise_pred + self.guidance_scale * total_guidance

        return guided_noise_pred

    def compute_temporal_diversity(
        self,
        latents: torch.Tensor,
        window_size: int = 10,
    ) -> torch.Tensor:
        """
        Compute temporal diversity across time windows.

        Args:
            latents: Audio latents (batch, channels, time, freq)
            window_size: Size of temporal window

        Returns:
            Temporal diversity scores
        """
        batch_size, channels, time_steps, freq_bins = latents.shape

        temporal_diversity = []

        for t in range(0, time_steps - window_size + 1, window_size // 2):
            window_latents = latents[:, :, t:t+window_size, :]
            window_flat = window_latents.view(batch_size, -1)

            diversity = self.rke_guidance.compute_relative_entropy(window_flat)
            temporal_diversity.append(diversity)

        return torch.stack(temporal_diversity)

    def compute_spectral_diversity(
        self,
        latents: torch.Tensor,
        freq_bins: int = 8,
    ) -> torch.Tensor:
        """
        Compute spectral diversity across frequency bands.

        Args:
            latents: Audio latents (batch, channels, time, freq)
            freq_bins: Number of frequency bins to analyze

        Returns:
            Spectral diversity scores
        """
        batch_size, channels, time_steps, freq_dim = latents.shape

        # Split frequency dimension into bins
        bin_size = freq_dim // freq_bins

        spectral_diversity = []

        for f in range(freq_bins):
            start_freq = f * bin_size
            end_freq = (f + 1) * bin_size if f < freq_bins - 1 else freq_dim

            freq_latents = latents[:, :, :, start_freq:end_freq]
            freq_flat = freq_latents.view(batch_size, -1)

            diversity = self.rke_guidance.compute_relative_entropy(freq_flat)
            spectral_diversity.append(diversity)

        return torch.stack(spectral_diversity)


def compute_pairwise_diversity(
    latents_list: List[torch.Tensor],
    kernel_type: str = "rbf",
) -> torch.Tensor:
    """
    Compute pairwise diversity between multiple latent sets.

    Args:
        latents_list: List of latent tensors
        kernel_type: Type of kernel to use

    Returns:
        Pairwise diversity matrix
    """
    n_sets = len(latents_list)
    diversity_matrix = torch.zeros(n_sets, n_sets)

    rke_guidance = RKEGuidance(kernel_type=kernel_type)

    for i in range(n_sets):
        for j in range(n_sets):
            if i == j:
                diversity_matrix[i, j] = 0.0
            else:
                latents_i = latents_list[i].view(latents_list[i].shape[0], -1)
                latents_j = latents_list[j].view(latents_list[j].shape[0], -1)

                # Compute cross-entropy between distributions
                diversity = rke_guidance.compute_relative_entropy(latents_i, latents_j)
                diversity_matrix[i, j] = diversity.item()

    return diversity_matrix


def adaptive_bandwidth_selection(
    latents: torch.Tensor,
    method: str = "median",
) -> float:
    """
    Adaptively select kernel bandwidth based on latent distribution.

    Args:
        latents: Latent representations
        method: Method for bandwidth selection ('median', 'scott', 'silverman')

    Returns:
        Selected bandwidth
    """
    latents_flat = latents.view(latents.shape[0], -1)
    distances = torch.cdist(latents_flat, latents_flat)

    if method == "median":
        # Use median of pairwise distances
        bandwidth = torch.median(distances[distances > 0]).item()

    elif method == "scott":
        # Scott's rule: bandwidth = n^(-1/(d+4)) * sigma
        n, d = latents_flat.shape
        sigma = torch.std(latents_flat)
        bandwidth = (n ** (-1/(d+4))) * sigma.item()

    elif method == "silverman":
        # Silverman's rule: bandwidth = (4*sigma^5/(3*n))^(1/5)
        n, d = latents_flat.shape
        sigma = torch.std(latents_flat)
        bandwidth = (4 * sigma.item()**5 / (3 * n)) ** (1/5)

    else:
        raise ValueError(f"Unknown bandwidth selection method: {method}")

    return bandwidth


def compute_diversity_metrics(
    latents: torch.Tensor,
    rke_guidance: RKEGuidance,
) -> Dict[str, float]:
    """
    Compute comprehensive diversity metrics for audio latents.

    Args:
        latents: Audio latents
        rke_guidance: RKE guidance instance

    Returns:
        Dictionary of diversity metrics
    """
    metrics = {}

    # Flatten latents for analysis
    latents_flat = latents.view(latents.shape[0], -1)

    # RKE diversity score
    metrics['rke_diversity'] = rke_guidance.compute_relative_entropy(latents_flat).item()

    # Pairwise distances
    distances = torch.cdist(latents_flat, latents_flat)
    metrics['mean_pairwise_distance'] = torch.mean(distances[distances > 0]).item()
    metrics['std_pairwise_distance'] = torch.std(distances[distances > 0]).item()

    # Kernel matrix properties
    kernel_matrix = rke_guidance.compute_kernel_matrix(latents_flat)
    metrics['kernel_matrix_trace'] = torch.trace(kernel_matrix).item()
    metrics['kernel_matrix_condition'] = torch.linalg.cond(kernel_matrix).item()

    # Entropy of marginal distributions
    for dim in range(latents_flat.shape[1]):
        dim_values = latents_flat[:, dim]
        # Simple histogram entropy
        hist = torch.histc(dim_values, bins=10)
        hist = hist / hist.sum()
        hist_entropy = -torch.sum(hist * torch.log(hist + 1e-8))
        metrics[f'dimension_{dim}_entropy'] = hist_entropy.item()

    return metrics
