"""SPARKE AudioLDM - Scalable Prompt-Aware Diversity Guidance for Audio Generation"""

__version__ = "0.1.0"

from .pipelines import SPARKEGuidedAudioLDMPipeline
from .utils import (
    load_audio,
    save_audio,
    compute_mel_spectrogram,
    normalize_audio,
    audio_to_latent,
    latent_to_audio,
)

# Aliases for API compatibility (simplest fallback)
SPARKEGuidedAudioLDMLargePipeline = SPARKEGuidedAudioLDMPipeline
SPARKEGuidedAudioLDMFullVocalsPipeline = SPARKEGuidedAudioLDMPipeline


def get_audioldm_pipeline(name: str = "audioldm") -> SPARKEGuidedAudioLDMPipeline:
    """Return a SPARKE-guided AudioLDM pipeline.

    This is a lightweight compatibility wrapper. Currently, all model types
    return the same pipeline implementation.
    """

    return SPARKEGuidedAudioLDMPipeline

__all__ = [
    "SPARKEGuidedAudioLDMPipeline",
    "SPARKEGuidedAudioLDMLargePipeline",
    "SPARKEGuidedAudioLDMFullVocalsPipeline",
    "get_audioldm_pipeline",
    "load_audio",
    "save_audio",
    "compute_mel_spectrogram",
    "normalize_audio",
    "audio_to_latent",
    "latent_to_audio",
]
