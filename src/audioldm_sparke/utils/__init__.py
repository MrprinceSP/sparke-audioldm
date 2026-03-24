"""
SPARKE AudioLDM Utilities.
Contains audio processing and RKE guidance utilities.
"""

from .audio_utils import (
    load_audio, save_audio, compute_mel_spectrogram,
    audio_to_latent, latent_to_audio, normalize_audio,
    compute_audio_features, pad_audio_to_length, trim_silence,
    audio_to_device, compute_fad_distance
)
from .rke_guidance_utils import (
    RKEGuidance, AudioRKEDiversityGuidance,
    compute_pairwise_diversity, adaptive_bandwidth_selection,
    compute_diversity_metrics
)

__all__ = [
    # Audio utilities
    "load_audio", "save_audio", "compute_mel_spectrogram",
    "audio_to_latent", "latent_to_audio", "normalize_audio",
    "compute_audio_features", "pad_audio_to_length", "trim_silence",
    "audio_to_device", "compute_fad_distance",
    # RKE guidance utilities
    "RKEGuidance", "AudioRKEDiversityGuidance",
    "compute_pairwise_diversity", "adaptive_bandwidth_selection",
    "compute_diversity_metrics",
]
