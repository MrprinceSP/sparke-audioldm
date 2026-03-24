"""
Audio processing utilities for SPARKE AudioLDM.
Handles loading, saving, and processing audio data for AudioLDM models.
"""

import numpy as np
import torch
import librosa
import soundfile as sf
from typing import Tuple, Optional, Union, Dict, Any
from pathlib import Path
import torchaudio
from ..settings import *


def load_audio(
    audio_path: Union[str, Path],
    sr: int = SAMPLE_RATE,
    mono: bool = True,
    duration: Optional[float] = None,
    normalize: bool = True,
) -> Tuple[np.ndarray, int]:
    """
    Load audio file from disk with AudioLDM-specific preprocessing.

    Args:
        audio_path: Path to audio file
        sr: Target sample rate (AudioLDM uses 16000)
        mono: Convert to mono if True
        duration: Load only first N seconds if specified
        normalize: Normalize audio to [-1, 1] range

    Returns:
        Tuple of (audio_data, sample_rate)
    """
    # Use torchaudio for better performance with PyTorch
    audio_tensor, file_sr = torchaudio.load(str(audio_path))

    # Convert to numpy for librosa compatibility
    audio = audio_tensor.numpy()

    if audio.ndim > 1:
        if mono:
            audio = audio.mean(axis=0)  # Convert to mono
        else:
            audio = audio[0]  # Take first channel

    # Resample if needed
    if file_sr != sr:
        audio = librosa.resample(audio, orig_sr=file_sr, target_sr=sr)

    # Trim duration if specified
    if duration is not None:
        max_samples = int(duration * sr)
        if len(audio) > max_samples:
            audio = audio[:max_samples]

    # Normalize
    if normalize:
        audio = audio / (np.max(np.abs(audio)) + 1e-7)
        audio = np.clip(audio, -1.0, 1.0)

    return audio.astype(np.float32), sr


def save_audio(
    audio: Union[np.ndarray, torch.Tensor],
    output_path: Union[str, Path],
    sr: int = SAMPLE_RATE,
    bit_depth: int = BIT_DEPTH,
    normalize: bool = True,
) -> None:
    """
    Save audio to file with AudioLDM-specific postprocessing.

    Args:
        audio: Audio array or tensor
        output_path: Output file path
        sr: Sample rate
        bit_depth: Bit depth for quantization
        normalize: Normalize before saving
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Convert to numpy if tensor
    if isinstance(audio, torch.Tensor):
        audio = audio.detach().cpu().numpy()

    # Ensure proper shape
    if audio.ndim > 1:
        audio = audio.squeeze()

    # Normalize
    if normalize:
        audio = audio / (np.max(np.abs(audio)) + 1e-7)
        audio = np.clip(audio, -1.0, 1.0)

    # Save with specified bit depth
    sf.write(str(output_path), audio, sr, subtype=f'PCM_{bit_depth}')


def compute_mel_spectrogram(
    audio: Union[np.ndarray, torch.Tensor],
    sr: int = SAMPLE_RATE,
    n_fft: int = N_FFT,
    n_mels: int = N_MELS,
    hop_length: int = HOP_LENGTH,
    win_length: int = WIN_LENGTH,
    fmin: float = FMIN,
    fmax: float = FMAX,
    power: float = 2.0,
    normalize: bool = True,
) -> torch.Tensor:
    """
    Compute mel-spectrogram for AudioLDM latent representation.

    Args:
        audio: Audio array or tensor
        sr: Sample rate
        n_fft: FFT size
        n_mels: Number of mel bins
        hop_length: Hop length for STFT
        win_length: Window length
        fmin: Minimum frequency
        fmax: Maximum frequency
        power: Power for spectrogram
        normalize: Normalize the spectrogram

    Returns:
        Mel-spectrogram as torch tensor (n_mels, time_steps)
    """
    if isinstance(audio, torch.Tensor):
        audio = audio.numpy()

    # Compute mel-spectrogram
    mel_spec = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_fft=n_fft,
        n_mels=n_mels,
        hop_length=hop_length,
        win_length=win_length,
        fmin=fmin,
        fmax=fmax,
        power=power,
    )

    # Convert to dB scale
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

    # Normalize to [0, 1]
    if normalize:
        mel_spec_db = (mel_spec_db - mel_spec_db.min()) / (mel_spec_db.max() - mel_spec_db.min() + 1e-7)

    return torch.from_numpy(mel_spec_db).float()


def audio_to_latent(
    audio: Union[np.ndarray, torch.Tensor],
    vae_model,
    sr: int = SAMPLE_RATE,
) -> torch.Tensor:
    """
    Convert audio waveform to latent representation using AudioLDM VAE.

    Args:
        audio: Audio waveform
        vae_model: AudioLDM VAE model
        sr: Sample rate

    Returns:
        Latent representation
    """
    if isinstance(audio, np.ndarray):
        audio = torch.from_numpy(audio).float()

    # Ensure proper shape (batch_size, channels, time)
    if audio.ndim == 1:
        audio = audio.unsqueeze(0).unsqueeze(0)  # (1, 1, time)
    elif audio.ndim == 2:
        audio = audio.unsqueeze(0)  # (1, channels, time)

    # Move to device
    audio = audio.to(vae_model.device)

    # Encode to latent space
    with torch.no_grad():
        latents = vae_model.encode(audio)

    return latents


def latent_to_audio(
    latents: torch.Tensor,
    vae_model,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """
    Convert latent representation back to audio waveform using AudioLDM VAE.

    Args:
        latents: Latent representation
        vae_model: AudioLDM VAE model
        sr: Sample rate

    Returns:
        Audio waveform as numpy array
    """
    # Move to device
    latents = latents.to(vae_model.device)

    # Decode from latent space
    with torch.no_grad():
        audio_tensor = vae_model.decode(latents)

    # Convert to numpy and squeeze
    audio = audio_tensor.squeeze().cpu().numpy()

    return audio.astype(np.float32)


def normalize_audio(
    audio: Union[np.ndarray, torch.Tensor],
    target_db: float = -20.0,
    max_db: float = 0.0,
) -> Union[np.ndarray, torch.Tensor]:
    """
    Normalize audio to target loudness using RMS normalization.

    Args:
        audio: Audio array or tensor
        target_db: Target loudness in dB
        max_db: Maximum allowed dB level

    Returns:
        Normalized audio
    """
    is_tensor = isinstance(audio, torch.Tensor)

    if is_tensor:
        audio_np = audio.detach().cpu().numpy()
    else:
        audio_np = audio.copy()

    # Compute RMS
    rms = np.sqrt(np.mean(audio_np ** 2))

    if rms == 0:
        return audio

    # Convert target dB to linear scale
    target_linear = 10 ** (target_db / 20.0)

    # Normalize
    normalized = audio_np * (target_linear / rms)

    # Apply soft clipping to prevent distortion
    normalized = np.tanh(normalized)

    # Ensure we don't exceed max_db
    max_linear = 10 ** (max_db / 20.0)
    normalized = np.clip(normalized, -max_linear, max_linear)

    if is_tensor:
        return torch.from_numpy(normalized).to(audio.device).type(audio.dtype)
    else:
        return normalized


def compute_audio_features(
    audio: Union[np.ndarray, torch.Tensor],
    sr: int = SAMPLE_RATE,
) -> Dict[str, float]:
    """
    Compute comprehensive audio features for analysis.

    Args:
        audio: Audio array or tensor
        sr: Sample rate

    Returns:
        Dictionary of audio features
    """
    if isinstance(audio, torch.Tensor):
        audio = audio.detach().cpu().numpy()

    features = {}

    # Temporal features
    features['rms_energy'] = float(np.sqrt(np.mean(audio ** 2)))
    features['duration'] = len(audio) / sr
    features['peak_amplitude'] = float(np.max(np.abs(audio)))
    features['zero_crossing_rate'] = float(np.mean(librosa.feature.zero_crossing_rate(audio)))

    # Spectral features
    features['spectral_centroid'] = float(np.mean(librosa.feature.spectral_centroid(y=audio, sr=sr)))
    features['spectral_rolloff'] = float(np.mean(librosa.feature.spectral_rolloff(y=audio, sr=sr)))
    features['spectral_bandwidth'] = float(np.mean(librosa.feature.spectral_bandwidth(y=audio, sr=sr)))

    # Chroma features
    chroma = librosa.feature.chroma_stft(y=audio, sr=sr)
    features['chroma_mean'] = float(np.mean(chroma))

    return features


def pad_audio_to_length(
    audio: Union[np.ndarray, torch.Tensor],
    target_length: int,
    mode: str = "constant",
) -> Union[np.ndarray, torch.Tensor]:
    """
    Pad audio to target length.

    Args:
        audio: Audio array or tensor
        target_length: Target length in samples
        mode: Padding mode ('constant', 'reflect', 'edge')

    Returns:
        Padded audio
    """
    current_length = len(audio)

    if current_length >= target_length:
        return audio

    pad_length = target_length - current_length

    if isinstance(audio, torch.Tensor):
        if mode == "constant":
            padding = torch.zeros(pad_length, dtype=audio.dtype, device=audio.device)
        elif mode == "reflect":
            padding = torch.flip(audio[-pad_length:], [0])
        else:  # edge
            padding = audio[-1:].repeat(pad_length)

        return torch.cat([audio, padding])
    else:
        if mode == "constant":
            padding = np.zeros(pad_length, dtype=audio.dtype)
        elif mode == "reflect":
            padding = np.flip(audio[-pad_length:])
        else:  # edge
            padding = np.full(pad_length, audio[-1], dtype=audio.dtype)

        return np.concatenate([audio, padding])


def trim_silence(
    audio: Union[np.ndarray, torch.Tensor],
    sr: int = SAMPLE_RATE,
    top_db: float = 30.0,
) -> Union[np.ndarray, torch.Tensor]:
    """
    Trim silence from audio ends.

    Args:
        audio: Audio array or tensor
        sr: Sample rate
        top_db: Threshold for silence detection

    Returns:
        Trimmed audio
    """
    if isinstance(audio, torch.Tensor):
        audio_np = audio.detach().cpu().numpy()
        trimmed, _ = librosa.effects.trim(audio_np, top_db=top_db)
        return torch.from_numpy(trimmed).to(audio.device).type(audio.dtype)
    else:
        trimmed, _ = librosa.effects.trim(audio, top_db=top_db)
        return trimmed


def audio_to_device(
    audio: Union[np.ndarray, torch.Tensor],
    device: str = "cpu"
) -> torch.Tensor:
    """Convert audio to torch tensor on specified device."""
    if isinstance(audio, np.ndarray):
        audio = torch.from_numpy(audio).float()

    return audio.to(device)


def compute_fad_distance(
    audio1: Union[np.ndarray, torch.Tensor],
    audio2: Union[np.ndarray, torch.Tensor],
    sr: int = SAMPLE_RATE,
) -> float:
    """
    Compute Fréchet Audio Distance between two audio samples.
    Used for measuring diversity in generated audio.

    Args:
        audio1: First audio sample
        audio2: Second audio sample
        sr: Sample rate

    Returns:
        FAD distance
    """
    # Convert to tensors
    if isinstance(audio1, np.ndarray):
        audio1 = torch.from_numpy(audio1)
    if isinstance(audio2, np.ndarray):
        audio2 = torch.from_numpy(audio2)

    # Compute mel-spectrograms
    mel1 = compute_mel_spectrogram(audio1, sr=sr)
    mel2 = compute_mel_spectrogram(audio2, sr=sr)

    # Flatten for statistical comparison
    mel1_flat = mel1.flatten()
    mel2_flat = mel2.flatten()

    # Compute means and covariances
    mu1, sigma1 = mel1_flat.mean(), torch.cov(mel1_flat.unsqueeze(0))
    mu2, sigma2 = mel2_flat.mean(), torch.cov(mel2_flat.unsqueeze(0))

    # Compute FAD
    diff = mu1 - mu2
    covmean = torch.sqrt(sigma1 * sigma2)

    if torch.isnan(covmean).any():
        return float('inf')

    fad = torch.sum(diff ** 2) + torch.trace(sigma1 + sigma2 - 2 * covmean)
    return fad.item()
