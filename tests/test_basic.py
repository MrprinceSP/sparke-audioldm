"""
Basic tests for SPARKE AudioLDM components.
"""

import pytest
import torch
import numpy as np
from unittest.mock import Mock, patch

# Test imports
def test_imports():
    """Test that all main components can be imported."""
    try:
        from audiolm_sparke import SPARKEGuidedAudioLDMPipeline
        from audiolm_sparke.models import CLAPTextEncoder, AudioLDMVAE, AudioLDMDiffusionUNet
        from audiolm_sparke.schedulers import AudioLDMScheduler
        from audiolm_sparke.utils import (
            load_audio, save_audio, compute_mel_spectrogram,
            RKEGuidance, AudioRKEDiversityGuidance
        )
        assert True
    except ImportError as e:
        pytest.fail(f"Import failed: {e}")


def test_rke_guidance_initialization():
    """Test RKE guidance initialization."""
    from audiolm_sparke.utils import RKEGuidance

    guidance = RKEGuidance(
        kernel_type="rbf",
        bandwidth=1.0,
        normalize_latents=True
    )

    assert guidance.kernel_type == "rbf"
    assert guidance.bandwidth == 1.0
    assert guidance.normalize_latents == True


def test_audio_rke_guidance_initialization():
    """Test audio-specific RKE guidance initialization."""
    from audiolm_sparke.utils import AudioRKEDiversityGuidance

    guidance = AudioRKEDiversityGuidance(
        guidance_scale=1.0,
        diversity_weight=0.1,
        temporal_weight=0.3,
        spectral_weight=0.7
    )

    assert guidance.guidance_scale == 1.0
    assert guidance.diversity_weight == 0.1
    assert guidance.temporal_weight == 0.3
    assert guidance.spectral_weight == 0.7


@patch('audiolm_sparke.models.clap_text_encoder.CLAP_Module')
def test_clap_text_encoder_initialization(mock_clap):
    """Test CLAP text encoder initialization."""
    mock_clap_instance = Mock()
    mock_clap.return_value = mock_clap_instance

    from audiolm_sparke.models import CLAPTextEncoder

    encoder = CLAPTextEncoder(
        model_path="test_path",
        enable_fusion=False
    )

    assert encoder.device == ("cuda" if torch.cuda.is_available() else "cpu")
    assert encoder.enable_fusion == False


@patch('audiolm_sparke.models.audioldm_vae.AutoencoderKL')
def test_audioldm_vae_initialization(mock_vae):
    """Test AudioLDM VAE initialization."""
    mock_vae_instance = Mock()
    mock_vae.return_value = mock_vae_instance

    from audiolm_sparke.models import AudioLDMVAE

    vae = AudioLDMVAE(
        model_path="test_path",
        sampling_rate=16000
    )

    assert vae.sampling_rate == 16000
    assert vae.scaling_factor == 0.18215


@patch('audiolm_sparke.models.audioldm_unet.UNet2DConditionModel')
def test_audioldm_unet_initialization(mock_unet):
    """Test AudioLDM UNet initialization."""
    mock_unet_instance = Mock()
    mock_unet.return_value = mock_unet_instance

    from audiolm_sparke.models import AudioLDMDiffusionUNet

    unet = AudioLDMDiffusionUNet(model_path="test_path")

    assert unet.device == ("cuda" if torch.cuda.is_available() else "cpu")


@patch('audiolm_sparke.schedulers.DDIMScheduler')
def test_scheduler_initialization(mock_scheduler):
    """Test AudioLDM scheduler initialization."""
    mock_scheduler_instance = Mock()
    mock_scheduler.return_value = mock_scheduler_instance

    from audiolm_sparke.schedulers import AudioLDMScheduler

    scheduler = AudioLDMScheduler(num_train_timesteps=1000)

    assert scheduler.num_inference_steps == 50


def test_audio_utils_basic():
    """Test basic audio utility functions."""
    from audiolm_sparke.utils.audio_utils import normalize_audio, pad_audio_to_length

    # Test normalize_audio
    audio = np.random.randn(1000).astype(np.float32)
    normalized = normalize_audio(audio)

    assert normalized.shape == audio.shape
    assert np.max(np.abs(normalized)) <= 1.0

    # Test pad_audio_to_length
    short_audio = np.random.randn(500).astype(np.float32)
    padded = pad_audio_to_length(short_audio, 1000)

    assert len(padded) == 1000
    assert np.array_equal(padded[:500], short_audio)


def test_rke_computation():
    """Test basic RKE computation."""
    from audiolm_sparke.utils import RKEGuidance

    guidance = RKEGuidance()

    # Create test latents
    latents = torch.randn(4, 128)  # 4 samples, 128 dimensions

    # Compute kernel matrix
    kernel_matrix = guidance.compute_kernel_matrix(latents)

    assert kernel_matrix.shape == (4, 4)
    assert torch.allclose(kernel_matrix, kernel_matrix.T)  # Should be symmetric

    # Compute entropy
    entropy = guidance.compute_entropy(kernel_matrix)

    assert isinstance(entropy.item(), float)
    assert entropy.item() >= 0


def test_diversity_metrics():
    """Test diversity metrics computation."""
    from audiolm_sparke.utils import compute_diversity_metrics, RKEGuidance

    guidance = RKEGuidance()
    latents = torch.randn(3, 64)

    metrics = compute_diversity_metrics(latents, guidance)

    required_keys = ['rke_diversity', 'mean_pairwise_distance', 'kernel_matrix_trace']
    for key in required_keys:
        assert key in metrics
        assert isinstance(metrics[key], float)


@pytest.mark.parametrize("kernel_type", ["rbf", "linear", "polynomial"])
def test_kernel_types(kernel_type):
    """Test different kernel types."""
    from audiolm_sparke.utils import RKEGuidance

    guidance = RKEGuidance(kernel_type=kernel_type)
    latents = torch.randn(3, 32)

    kernel_matrix = guidance.compute_kernel_matrix(latents)

    assert kernel_matrix.shape == (3, 3)
    assert torch.all(kernel_matrix >= 0)  # Kernels should be positive


if __name__ == "__main__":
    pytest.main([__file__])
