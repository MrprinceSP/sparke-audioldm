## Troubleshooting: Missing Model Files

If you encounter an error like:

```
FileNotFoundError: Required model file 'diffusion_pytorch_model.safetensors' not found in directory '...'.
```

This means the required model weights were not found in the expected directory. To resolve:

1. If using a local model path, download the correct model files (e.g., `diffusion_pytorch_model.safetensors`) from the official HuggingFace repository for [cvssp/audioldm](https://huggingface.co/cvssp/audioldm) or your chosen model.
2. Place the downloaded files in the specified directory (matching your `settings.py` or the model path you provided).
3. If using a HuggingFace model id, ensure you have internet access and the `diffusers` library will handle downloading automatically.
4. If you still see this error, check that the directory and file names are correct and match the expected structure.

For more help, see the [HuggingFace AudioLDM model page](https://huggingface.co/cvssp/audioldm) or open an issue in this repository.
# SPARKE AudioLDM: Improving Diversity in Audio Generation via SPARKE

**SPARKE: Scalable Prompt-Aware Diversity Guidance in Audio Generation via RKE Score**

---

## Overview

This repository contains the official implementation of **SPARKE** adapted for audio generation using **AudioLDM** (Audio Latent Diffusion Models). SPARKE introduces conditional entropy-guided sampling that dynamically adapts to semantically similar prompts and supports scalable audio generation with improved diversity.

This is the audio equivalent of the SPARKE-Diffusers project, extending AudioLDM with SPARKE's diversity guidance mechanisms for sound generation.

> Original SPARKE Project: [https://mjalali.github.io/SPARKE](https://mjalali.github.io/SPARKE)

---

## Abstract

While AudioLDM models excel at generating high-fidelity audio from text prompts, achieving sufficient diversity—particularly within semantically similar prompts—remains a challenge. SPARKE for AudioLDM applies the principles of prompt-aware diversity guidance to audio generation.

In this work, we propose **SPARKE for AudioLDM**: _Scalable Prompt-Aware Diversity Guidance in Audio Generation via RKE Score_. SPARKE leverages **conditional entropy** to guide the sampling process with respect to prompt-localized diversity in the latent audio space. By employing **Conditional Latent RKE Score Guidance**, we reduce computational complexity while enabling efficient large-scale audio generation. We integrate SPARKE into AudioLDM pipelines and demonstrate improved diversity without additional inference overhead.

---

## Supported Pipelines

The following AudioLDM models have been extended with SPARKE guidance:

| Model Type                    | Implementation                                  |
|-------------------------------|------------------------------------------------|
| AudioLDM (Base)               | `SPARKEGuidedAudioLDMPipeline`                 |
| AudioLDM (Large)              | `SPARKEGuidedAudioLDMLargePipeline`            |
| AudioLDM (Full Vocals)        | `SPARKEGuidedAudioLDMFullVocalsPipeline`       |
| AudioLDM + Conditioning       | `SPARKEGuidedAudioLDMWithConditioningPipeline` |

Each pipeline supports both entropy-based and kernel-based guidance (e.g., RKE, Conditional RKE) in a prompt-aware and scalable fashion.

---

## Installation

1. Clone this repository:
```bash
git clone https://github.com/your-org/sparke-audioldm.git
cd sparke-audioldm
pip install -r requirements.txt
```

2. Install AudioLDM and dependencies:
```bash
pip install audiolm-pytorch
# or from source: pip install git+https://github.com/lucidrains/audiolm-pytorch.git
```

## Usage

You can directly import and use the SPARKE-enabled audio generation pipelines:

```python
from audioldm_sparke import get_audioldm_pipeline

pipe = get_audioldm_pipeline(name='audioldm_large')

# Generate diverse audio with SPARKE guidance
audio = pipe(
    prompt="gentle rain falling on leaves in a forest",
    guidance_scale=7.5,
    criteria='vendi',
    algorithm='cond-rke',
    criteria_guidance_scale=0.4,
    duration=10.0,
    kernel='gaussian',
    sigma_latent=0.8,
    sigma_text=0.35,
    guidance_freq=10,
    use_latents_for_guidance=True,
    regularize=False,
).audio[0]

# Save the generated audio
audio.save("rain_forest.wav", sr=16000)
```

## Features

- ✅ **Prompt-Aware Diversity**: Guidance respects semantic similarity of prompts
- ✅ **Scalable RKE Guidance**: O(n) complexity instead of O(n³)
- ✅ **Multiple Models**: Support for various AudioLDM variants
- ✅ **Flexible Guidance**: Switch between entropy, Vendi, and RKE scoring
- ✅ **Production Ready**: Efficient inference without overhead
- ✅ **Audio-Specific**: Optimized for spectrogram and waveform representations

## Architecture

```
Text Prompt
    ↓
CLAP Text Encoder
    ↓
Audio VAE Encoding
    ↓
Latent Space Guidance (RKE Score)
    ↓
Diffusion UNet Denoising
    ↓
Audio VAE Decoding
    ↓
High-Quality Audio Output
```

## Key Differences from Image Generation

1. **Temporal Audio Structure**: Audio has rich temporal dependencies beyond images
2. **Spectrogram Latents**: AudioLDM uses mel-spectrogram representations
3. **CLAP Conditioning**: Uses Contrastive Language-Audio Pretraining
4. **VAE Compression**: Audio compressed to latent space before diffusion
5. **Duration Flexibility**: Variable-length audio generation

## Project Structure

```
sparke-audioldm/
├── src/audioldm_sparke/
│   ├── pipelines/              # SPARKE-enabled audio generation pipelines
│   ├── models/                 # AudioLDM model wrappers
│   ├── vae/                    # Audio VAE for compression/decompression
│   ├── schedulers/             # Sampling schedulers
│   ├── utils/                  # Audio processing and RKE guidance utilities
│   └── __init__.py
├── examples/                   # Usage examples and demos
├── benchmarks/                 # Performance benchmarking
├── scripts/                    # Utility scripts
├── docs/                       # Documentation
├── pyproject.toml
├── settings.py                 # Configuration paths
├── requirements.txt
├── generate_sparke_audio.py    # Main generation script
└── sparke_audioldm_demo.ipynb   # Jupyter notebook with examples
```

---

## Citation

If you use SPARKE for AudioLDM, please cite the original SPARKE work and AudioLDM:

```bibtex
@article{jalali2025sparke,
    author = {Mohammad Jalali and Haoyu Lei and Amin Gohari and Farzan Farnia},
    title = {SPARKE: Scalable Prompt-Aware Diversity Guidance in Diffusion Models via RKE Score},
    journal = {arXiv preprint arXiv:2506.10173},
    year = {2025},
    url = {https://arxiv.org/abs/2506.10173},
}

@inproceedings{liu2023audioldm,
    title={AudioLDM: Text-to-Audio Generation with Latent Diffusion Models},
    author={Liu, Haohe and Chen, Zehua and Yuan, Yi and Mei, Xinhao and Liu, Xubo and Mandic, Danilo and Wang, Wenwu and Plumbley, Mark D},
    booktitle={International Conference on Machine Learning},
    year={2023},
}
```

---

## License

This project is licensed under the Apache License 2.0. See [LICENSE](LICENSE) for details.

---

## Contributing

We welcome contributions! Please read [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

---

## Support

For issues, questions, or suggestions, please open an issue on GitHub or contact the maintainers.
