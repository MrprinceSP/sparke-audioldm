"""
SPARKE AudioLDM Example Script.
Demonstrates how to use the SPARKE-guided AudioLDM pipeline for diversity-controlled audio generation.
"""

import torch
import numpy as np
from pathlib import Path
import argparse
import logging
from typing import List, Optional

# Import SPARKE AudioLDM components
from audiolm_sparke import SPARKEGuidedAudioLDMPipeline
from audiolm_sparke.utils import save_audio, compute_audio_features

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def generate_audio_with_sparke(
    prompt: str,
    output_path: str = "generated_audio.wav",
    audio_length_in_s: float = 10.0,
    num_inference_steps: int = 50,
    guidance_scale: float = 2.5,
    diversity_guidance_scale: float = 1.0,
    num_waveforms_per_prompt: int = 3,
    seed: Optional[int] = None,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> dict:
    """
    Generate audio using SPARKE-guided AudioLDM.

    Args:
        prompt: Text prompt for audio generation
        output_path: Path to save generated audio
        audio_length_in_s: Length of generated audio in seconds
        num_inference_steps: Number of diffusion steps
        guidance_scale: Classifier-free guidance scale
        diversity_guidance_scale: SPARKE diversity guidance scale
        num_waveforms_per_prompt: Number of waveforms to generate
        seed: Random seed for reproducibility
        device: Device to run generation on

    Returns:
        Dictionary with generation results and metrics
    """
    logger.info(f"Generating audio with prompt: '{prompt}'")
    logger.info(f"Using device: {device}")

    # Set random seed for reproducibility
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)

    try:
        # Load SPARKE AudioLDM pipeline
        # Note: You'll need to provide the actual model paths
        pipeline = SPARKEGuidedAudioLDMPipeline.from_pretrained(
            "cvssp/audioldm",  # Replace with actual AudioLDM model path
            rke_guidance_config={
                "guidance_scale": diversity_guidance_scale,
                "diversity_weight": 0.1,
                "temporal_weight": 0.3,
                "spectral_weight": 0.7,
            }
        )
        pipeline = pipeline.to(device)

        logger.info("Pipeline loaded successfully")

        # Generate audio
        with torch.autocast(device_type=device, dtype=torch.float16):
            result = pipeline(
                prompt=prompt,
                audio_length_in_s=audio_length_in_s,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                diversity_guidance_scale=diversity_guidance_scale,
                num_waveforms_per_prompt=num_waveforms_per_prompt,
                generator=torch.Generator(device=device).manual_seed(seed) if seed else None,
            )

        audio = result.audio
        diversity_score = result.diversity_score
        guidance_metrics = result.guidance_metrics

        logger.info(".3f")
        logger.info(f"Audio shape: {audio.shape}")

        # Save generated audio
        if isinstance(audio, torch.Tensor):
            audio_np = audio.cpu().numpy()
        else:
            audio_np = audio

        # Save each generated waveform
        output_path = Path(output_path)
        saved_files = []

        if num_waveforms_per_prompt > 1:
            for i in range(num_waveforms_per_prompt):
                file_path = output_path.parent / f"{output_path.stem}_{i+1}{output_path.suffix}"
                save_audio(audio_np[i], str(file_path))
                saved_files.append(str(file_path))

                # Compute features for each audio
                features = compute_audio_features(audio_np[i])
                logger.info(f"Audio {i+1} features: RMS={features['rms_energy']:.4f}, "
                          f"Duration={features['duration']:.2f}s")
        else:
            save_audio(audio_np.squeeze(), str(output_path))
            saved_files.append(str(output_path))

            features = compute_audio_features(audio_np.squeeze())
            logger.info(f"Audio features: RMS={features['rms_energy']:.4f}, "
                      f"Duration={features['duration']:.2f}s")

        # Return results
        return {
            "audio": audio_np,
            "diversity_score": diversity_score,
            "guidance_metrics": guidance_metrics,
            "saved_files": saved_files,
            "features": features if num_waveforms_per_prompt == 1 else None,
        }

    except Exception as e:
        logger.error(f"Error during audio generation: {str(e)}")
        raise


def batch_generate_audio(
    prompts: List[str],
    output_dir: str = "generated_audio",
    **generation_kwargs
) -> List[dict]:
    """
    Generate audio for multiple prompts in batch.

    Args:
        prompts: List of text prompts
        output_dir: Directory to save generated audio
        **generation_kwargs: Additional generation arguments

    Returns:
        List of generation results
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)

    results = []

    for i, prompt in enumerate(prompts):
        logger.info(f"Processing prompt {i+1}/{len(prompts)}")

        # Create unique output path for each prompt
        safe_prompt = "".join(c for c in prompt if c.isalnum() or c in (' ', '-', '_')).rstrip()
        safe_prompt = safe_prompt.replace(' ', '_')[:50]  # Limit length
        output_path = output_dir / f"audio_{i+1}_{safe_prompt}.wav"

        try:
            result = generate_audio_with_sparke(
                prompt=prompt,
                output_path=str(output_path),
                **generation_kwargs
            )
            results.append(result)

        except Exception as e:
            logger.error(f"Failed to generate audio for prompt '{prompt}': {str(e)}")
            results.append({"error": str(e), "prompt": prompt})

    return results


def compare_diversity_levels(
    prompt: str,
    diversity_scales: List[float] = [0.0, 0.5, 1.0, 2.0],
    output_dir: str = "diversity_comparison",
    **generation_kwargs
) -> dict:
    """
    Compare audio generation with different diversity guidance scales.

    Args:
        prompt: Text prompt for generation
        diversity_scales: List of diversity guidance scales to test
        output_dir: Directory to save comparison results
        **generation_kwargs: Additional generation arguments

    Returns:
        Dictionary with comparison results
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)

    results = {}

    for scale in diversity_scales:
        logger.info(f"Testing diversity scale: {scale}")

        output_path = output_dir / f"diversity_{scale}.wav"

        result = generate_audio_with_sparke(
            prompt=prompt,
            output_path=str(output_path),
            diversity_guidance_scale=scale,
            **generation_kwargs
        )

        results[scale] = result

        logger.info(f"Scale {scale}: Diversity score = {result['diversity_score']:.4f}")

    return results


def main():
    """Main function for command-line usage."""
    parser = argparse.ArgumentParser(description="SPARKE AudioLDM Audio Generation")
    parser.add_argument("--prompt", type=str, required=True,
                       help="Text prompt for audio generation")
    parser.add_argument("--output", type=str, default="generated_audio.wav",
                       help="Output audio file path")
    parser.add_argument("--length", type=float, default=10.0,
                       help="Audio length in seconds")
    parser.add_argument("--steps", type=int, default=50,
                       help="Number of inference steps")
    parser.add_argument("--guidance", type=float, default=2.5,
                       help="Classifier-free guidance scale")
    parser.add_argument("--diversity", type=float, default=1.0,
                       help="SPARKE diversity guidance scale")
    parser.add_argument("--num-variations", type=int, default=1,
                       help="Number of audio variations to generate")
    parser.add_argument("--seed", type=int, default=None,
                       help="Random seed for reproducibility")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                       help="Device to run generation on")
    parser.add_argument("--batch-file", type=str, default=None,
                       help="File with prompts (one per line) for batch generation")
    parser.add_argument("--compare-diversity", action="store_true",
                       help="Compare different diversity guidance scales")

    args = parser.parse_args()

    # Configure generation kwargs
    generation_kwargs = {
        "audio_length_in_s": args.length,
        "num_inference_steps": args.steps,
        "guidance_scale": args.guidance,
        "diversity_guidance_scale": args.diversity,
        "num_waveforms_per_prompt": args.num_variations,
        "seed": args.seed,
        "device": args.device,
    }

    try:
        if args.batch_file:
            # Batch generation from file
            with open(args.batch_file, 'r') as f:
                prompts = [line.strip() for line in f if line.strip()]

            logger.info(f"Processing {len(prompts)} prompts from {args.batch_file}")
            results = batch_generate_audio(
                prompts=prompts,
                output_dir=Path(args.output).parent,
                **generation_kwargs
            )

            logger.info(f"Batch generation completed. Results saved to {Path(args.output).parent}")

        elif args.compare_diversity:
            # Compare diversity levels
            results = compare_diversity_levels(
                prompt=args.prompt,
                output_dir=args.output.replace('.wav', '_comparison'),
                **generation_kwargs
            )

            logger.info("Diversity comparison completed")
            for scale, result in results.items():
                logger.info(f"Scale {scale}: Diversity = {result['diversity_score']:.4f}")

        else:
            # Single prompt generation
            result = generate_audio_with_sparke(
                prompt=args.prompt,
                output_path=args.output,
                **generation_kwargs
            )

            logger.info("Audio generation completed successfully!")
            logger.info(f"Diversity score: {result['diversity_score']:.4f}")
            logger.info(f"Saved to: {result['saved_files'][0]}")

    except Exception as e:
        logger.error(f"Generation failed: {str(e)}")
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
