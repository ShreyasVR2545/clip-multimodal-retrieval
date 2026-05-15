"""
Run the full CLIP Multimodal Retrieval pipeline end-to-end.

Executes all four stages in sequence:
    1. Zero-shot classification on CIFAR-100
    2. Build FAISS search index
    3. LoRA fine-tuning on EuroSAT
    4. Evaluate retrieval (base vs fine-tuned)

Usage:
    python run_all.py [--device cuda] [--skip-training]
"""

import argparse
import subprocess
import sys
from pathlib import Path


SCRIPTS = [
    ("Zero-Shot Classification", "scripts/run_zero_shot.py"),
    ("Build FAISS Index", "scripts/build_index.py"),
    ("LoRA Fine-Tuning", "scripts/train_lora.py"),
    ("Retrieval Evaluation", "scripts/evaluate_retrieval.py"),
]


def run_stage(name: str, script: str, extra_args: list[str] = None):
    """Run a pipeline stage as a subprocess."""
    print(f"\n{'='*60}")
    print(f"  STAGE: {name}")
    print(f"{'='*60}\n")

    cmd = [sys.executable, script] + (extra_args or [])
    result = subprocess.run(cmd, cwd=str(Path(__file__).parent))

    if result.returncode != 0:
        print(f"\n❌ Stage '{name}' failed with exit code {result.returncode}")
        sys.exit(result.returncode)

    print(f"\n✅ {name} — Complete")


def main():
    parser = argparse.ArgumentParser(description="Run full CLIP retrieval pipeline")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--skip-training", action="store_true",
                        help="Skip LoRA training (use existing checkpoint)")
    args = parser.parse_args()

    device_args = ["--device", args.device]

    for name, script in SCRIPTS:
        if args.skip_training and "train_lora" in script:
            print(f"\n⏭ Skipping: {name}")
            continue
        run_stage(name, script, extra_args=device_args)

    print("\n" + "=" * 60)
    print("  ALL STAGES COMPLETE")
    print("=" * 60)
    print("\nResults saved to ./outputs/results/")
    print("Launch demo:  python app.py --share")


if __name__ == "__main__":
    main()
