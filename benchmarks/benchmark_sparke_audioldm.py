"""
SPARKE AudioLDM Benchmark Script.
Benchmarks the performance and diversity of SPARKE-guided AudioLDM generation.
"""

import torch
import numpy as np
import time
from pathlib import Path
import json
import logging
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
import psutil
import GPUtil

# Import SPARKE AudioLDM components
from audiolm_sparke import SPARKEGuidedAudioLDMPipeline
from audiolm_sparke.utils import (
    compute_audio_features, compute_fad_distance,
    load_audio, save_audio
)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class BenchmarkResult:
    """Container for benchmark results."""
    prompt: str
    generation_time: float
    diversity_score: float
    audio_features: Dict[str, float]
    memory_usage: Dict[str, float]
    gpu_usage: Optional[Dict[str, float]] = None
    guidance_metrics: List[Dict[str, Any]] = None


class SPARKEAudioLDMBenchmark:
    """
    Benchmark suite for SPARKE AudioLDM performance evaluation.
    """

    def __init__(
        self,
        pipeline: SPARKEGuidedAudioLDMPipeline,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ):
        self.pipeline = pipeline.to(device)
        self.device = device

        # Benchmark test prompts
        self.test_prompts = [
            "A serene piano melody in a quiet room",
            "Heavy metal guitar riff with distortion",
            "Jazz saxophone improvisation",
            "Electronic dance music beat",
            "Classical orchestra playing Beethoven",
            "Folk acoustic guitar strumming",
            "Hip hop beat with heavy bass",
            "Ambient nature sounds with birds",
            "Rock band playing loud and energetic",
            "Soft violin solo with reverb",
        ]

        # Diversity test configurations
        self.diversity_configs = [
            {"diversity_guidance_scale": 0.0, "name": "no_diversity"},
            {"diversity_guidance_scale": 0.5, "name": "low_diversity"},
            {"diversity_guidance_scale": 1.0, "name": "medium_diversity"},
            {"diversity_guidance_scale": 2.0, "name": "high_diversity"},
        ]

    def measure_memory_usage(self) -> Dict[str, float]:
        """Measure current memory usage."""
        memory = psutil.virtual_memory()

        result = {
            "total_memory_gb": memory.total / (1024**3),
            "available_memory_gb": memory.available / (1024**3),
            "used_memory_gb": memory.used / (1024**3),
            "memory_percent": memory.percent,
        }

        # Add GPU memory if available
        if torch.cuda.is_available():
            try:
                gpu_memory = torch.cuda.get_device_properties(0)
                result["gpu_total_memory_gb"] = gpu_memory.total_memory / (1024**3)
                result["gpu_allocated_memory_gb"] = torch.cuda.memory_allocated(0) / (1024**3)
                result["gpu_reserved_memory_gb"] = torch.cuda.memory_reserved(0) / (1024**3)
            except Exception:
                pass

        return result

    def measure_gpu_usage(self) -> Optional[Dict[str, float]]:
        """Measure GPU usage if available."""
        try:
            gpus = GPUtil.getGPUs()
            if gpus:
                gpu = gpus[0]
                return {
                    "gpu_load_percent": gpu.load * 100,
                    "gpu_memory_used_percent": gpu.memoryUsed * 100 / gpu.memoryTotal,
                    "gpu_temperature": gpu.temperature,
                }
        except Exception:
            pass
        return None

    def benchmark_single_generation(
        self,
        prompt: str,
        num_variations: int = 3,
        **generation_kwargs
    ) -> BenchmarkResult:
        """
        Benchmark a single audio generation.

        Args:
            prompt: Text prompt
            num_variations: Number of variations to generate
            **generation_kwargs: Additional generation arguments

        Returns:
            Benchmark result
        """
        logger.info(f"Benchmarking prompt: '{prompt}'")

        # Measure initial memory
        initial_memory = self.measure_memory_usage()
        initial_gpu = self.measure_gpu_usage()

        # Start timing
        start_time = time.time()

        # Generate audio
        with torch.no_grad():
            result = self.pipeline(
                prompt=prompt,
                num_waveforms_per_prompt=num_variations,
                **generation_kwargs
            )

        # End timing
        generation_time = time.time() - start_time

        # Measure final memory
        final_memory = self.measure_memory_usage()
        final_gpu = self.measure_gpu_usage()

        # Compute audio features
        audio = result.audio
        if isinstance(audio, torch.Tensor):
            audio_np = audio.cpu().numpy()
        else:
            audio_np = audio

        # Analyze features for each variation
        all_features = []
        for i in range(num_variations):
            features = compute_audio_features(audio_np[i] if num_variations > 1 else audio_np)
            all_features.append(features)

        # Average features across variations
        avg_features = {}
        for key in all_features[0].keys():
            avg_features[key] = np.mean([f[key] for f in all_features])

        # Compute diversity between variations
        if num_variations > 1:
            diversity_scores = []
            for i in range(num_variations):
                for j in range(i+1, num_variations):
                    fad = compute_fad_distance(audio_np[i], audio_np[j])
                    diversity_scores.append(fad)
            avg_diversity = np.mean(diversity_scores)
        else:
            avg_diversity = 0.0

        # Memory usage delta
        memory_usage = {
            "memory_delta_gb": final_memory["used_memory_gb"] - initial_memory["used_memory_gb"],
            "peak_memory_gb": final_memory["used_memory_gb"],
        }

        if final_gpu and initial_gpu:
            gpu_usage = {
                "gpu_memory_delta_gb": (
                    final_memory.get("gpu_allocated_memory_gb", 0) -
                    initial_memory.get("gpu_allocated_memory_gb", 0)
                ),
                "peak_gpu_memory_gb": final_memory.get("gpu_allocated_memory_gb", 0),
            }
        else:
            gpu_usage = None

        return BenchmarkResult(
            prompt=prompt,
            generation_time=generation_time,
            diversity_score=avg_diversity,
            audio_features=avg_features,
            memory_usage=memory_usage,
            gpu_usage=gpu_usage,
            guidance_metrics=result.guidance_metrics,
        )

    def benchmark_diversity_control(
        self,
        prompt: str = "A musical instrument playing a melody",
        num_runs: int = 3,
        **base_kwargs
    ) -> Dict[str, List[BenchmarkResult]]:
        """
        Benchmark diversity control across different guidance scales.

        Args:
            prompt: Test prompt
            num_runs: Number of runs per configuration
            **base_kwargs: Base generation arguments

        Returns:
            Results organized by diversity configuration
        """
        results = {}

        for config in self.diversity_configs:
            config_name = config["name"]
            diversity_scale = config["diversity_guidance_scale"]

            logger.info(f"Benchmarking {config_name} (scale={diversity_scale})")

            config_results = []
            for run in range(num_runs):
                result = self.benchmark_single_generation(
                    prompt=prompt,
                    diversity_guidance_scale=diversity_scale,
                    **base_kwargs
                )
                config_results.append(result)

            results[config_name] = config_results

        return results

    def benchmark_throughput(
        self,
        prompts: List[str],
        batch_size: int = 1,
        **generation_kwargs
    ) -> Dict[str, float]:
        """
        Benchmark generation throughput.

        Args:
            prompts: List of prompts to generate
            batch_size: Batch size for generation
            **generation_kwargs: Generation arguments

        Returns:
            Throughput metrics
        """
        logger.info(f"Benchmarking throughput with {len(prompts)} prompts")

        start_time = time.time()

        # Generate all prompts
        for i in range(0, len(prompts), batch_size):
            batch_prompts = prompts[i:i+batch_size]

            for prompt in batch_prompts:
                _ = self.benchmark_single_generation(prompt, **generation_kwargs)

        total_time = time.time() - start_time

        # Calculate metrics
        total_audio_seconds = len(prompts) * generation_kwargs.get("audio_length_in_s", 10.0)
        total_generation_time = total_time

        return {
            "total_prompts": len(prompts),
            "total_audio_seconds": total_audio_seconds,
            "total_generation_time_seconds": total_generation_time,
            "audio_seconds_per_second": total_audio_seconds / total_generation_time,
            "prompts_per_second": len(prompts) / total_generation_time,
            "average_time_per_prompt": total_generation_time / len(prompts),
        }

    def run_full_benchmark(
        self,
        output_dir: str = "benchmark_results",
        num_test_prompts: int = 5,
        **generation_kwargs
    ) -> Dict[str, Any]:
        """
        Run complete benchmark suite.

        Args:
            output_dir: Directory to save results
            num_test_prompts: Number of test prompts to use
            **generation_kwargs: Generation arguments

        Returns:
            Complete benchmark results
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True)

        logger.info("Starting full SPARKE AudioLDM benchmark")

        # Select subset of test prompts
        test_prompts = self.test_prompts[:num_test_prompts]

        results = {
            "timestamp": time.time(),
            "device": self.device,
            "generation_config": generation_kwargs,
        }

        # 1. Single prompt performance benchmark
        logger.info("Running single prompt performance benchmark")
        single_results = []
        for prompt in test_prompts:
            result = self.benchmark_single_generation(prompt, **generation_kwargs)
            single_results.append(result.__dict__)

        results["single_prompt_benchmark"] = single_results

        # 2. Diversity control benchmark
        logger.info("Running diversity control benchmark")
        diversity_results = self.benchmark_diversity_control(
            prompt=test_prompts[0],
            **generation_kwargs
        )

        # Convert results to dicts
        results["diversity_benchmark"] = {}
        for config_name, config_results in diversity_results.items():
            results["diversity_benchmark"][config_name] = [
                result.__dict__ for result in config_results
            ]

        # 3. Throughput benchmark
        logger.info("Running throughput benchmark")
        throughput_results = self.benchmark_throughput(
            prompts=test_prompts,
            **generation_kwargs
        )
        results["throughput_benchmark"] = throughput_results

        # Save results
        results_file = output_dir / "benchmark_results.json"
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2, default=str)

        logger.info(f"Benchmark completed. Results saved to {results_file}")

        return results

    def generate_report(
        self,
        results: Dict[str, Any],
        output_file: str = "benchmark_report.md"
    ) -> None:
        """
        Generate a human-readable benchmark report.

        Args:
            results: Benchmark results
            output_file: Output file for report
        """
        report = f"""# SPARKE AudioLDM Benchmark Report

Generated on: {time.ctime(results['timestamp'])}
Device: {results['device']}

## Configuration
- Audio Length: {results['generation_config'].get('audio_length_in_s', 'N/A')} seconds
- Inference Steps: {results['generation_config'].get('num_inference_steps', 'N/A')}
- Guidance Scale: {results['generation_config'].get('guidance_scale', 'N/A')}

## Single Prompt Performance

| Prompt | Generation Time (s) | Diversity Score | Memory Usage (GB) |
|--------|-------------------|----------------|-------------------|
"""

        for result in results['single_prompt_benchmark']:
            report += f"| {result['prompt'][:50]}... | {result['generation_time']:.2f} | {result['diversity_score']:.4f} | {result['memory_usage']['peak_memory_gb']:.2f} |\n"

        report += "\n## Diversity Control Results\n\n"

        for config_name, config_results in results['diversity_benchmark'].items():
            avg_diversity = np.mean([r['diversity_score'] for r in config_results])
            avg_time = np.mean([r['generation_time'] for r in config_results])

            report += f"### {config_name.replace('_', ' ').title()}\n"
            report += f"- Average Diversity Score: {avg_diversity:.4f}\n"
            report += f"- Average Generation Time: {avg_time:.2f}s\n\n"

        report += "## Throughput Performance\n\n"
        throughput = results['throughput_benchmark']
        report += f"- Total Prompts: {throughput['total_prompts']}\n"
        report += f"- Audio Seconds per Second: {throughput['audio_seconds_per_second']:.2f}\n"
        report += f"- Prompts per Second: {throughput['prompts_per_second']:.2f}\n"
        report += f"- Average Time per Prompt: {throughput['average_time_per_prompt']:.2f}s\n"

        with open(output_file, 'w') as f:
            f.write(report)

        logger.info(f"Report generated: {output_file}")


def main():
    """Main function for command-line benchmarking."""
    import argparse

    parser = argparse.ArgumentParser(description="SPARKE AudioLDM Benchmark")
    parser.add_argument("--model-path", type=str, default="cvssp/audioldm",
                       help="Path to AudioLDM model")
    parser.add_argument("--output-dir", type=str, default="benchmark_results",
                       help="Output directory for results")
    parser.add_argument("--num-prompts", type=int, default=3,
                       help="Number of test prompts to use")
    parser.add_argument("--audio-length", type=float, default=5.0,
                       help="Audio length in seconds")
    parser.add_argument("--steps", type=int, default=25,
                       help="Number of inference steps")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                       help="Device to run benchmark on")

    args = parser.parse_args()

    try:
        # Initialize pipeline
        logger.info("Loading SPARKE AudioLDM pipeline...")
        pipeline = SPARKEGuidedAudioLDMPipeline.from_pretrained(
            args.model_path,
            rke_guidance_config={
                "guidance_scale": 1.0,
                "diversity_weight": 0.1,
                "temporal_weight": 0.3,
                "spectral_weight": 0.7,
            }
        )

        # Initialize benchmark
        benchmark = SPARKEAudioLDMBenchmark(pipeline, device=args.device)

        # Run benchmark
        results = benchmark.run_full_benchmark(
            output_dir=args.output_dir,
            num_test_prompts=args.num_prompts,
            audio_length_in_s=args.audio_length,
            num_inference_steps=args.steps,
            guidance_scale=2.5,
            diversity_guidance_scale=1.0,
            num_waveforms_per_prompt=2,
        )

        # Generate report
        benchmark.generate_report(results, f"{args.output_dir}/benchmark_report.md")

        logger.info("Benchmark completed successfully!")

    except Exception as e:
        logger.error(f"Benchmark failed: {str(e)}")
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
