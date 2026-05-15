"""
Run zero-shot classification on CIFAR-100 using CLIP.

No training involved — we simply compare each test image's CLIP embedding
against text embeddings of all 100 class prompts and pick the best match.

Usage:
    python scripts/run_zero_shot.py [--device cuda] [--batch-size 256]

Expected results (CLIP ViT-B/32):
    Top-1: ~63-65%   Top-5: ~88-90%
"""

import sys
import argparse
import json
import numpy as np
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import ProjectConfig
from models import CLIPWrapper
from data import CIFAR100Dataset, CIFAR100_CLASSES, get_cifar100_prompts
from evaluation import zero_shot_accuracy


def main():
    parser = argparse.ArgumentParser(description="CLIP zero-shot classification on CIFAR-100")
    parser.add_argument("--device", type=str, default=None, help="cuda or cpu")
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()

    config = ProjectConfig()

    # --- Load model ---
    clip = CLIPWrapper(
        model_name=config.clip.model_name,
        device=args.device or ("cuda" if __import__("torch").cuda.is_available() else "cpu"),
    )

    # --- Load dataset ---
    print("\n[1/3] Loading CIFAR-100 test set...")
    dataset = CIFAR100Dataset(root=str(config.data.data_dir), split="test")
    images = [dataset[i][0] for i in tqdm(range(len(dataset)), desc="Loading images")]
    labels = np.array([dataset[i][1] for i in range(len(dataset))])

    # --- Encode ---
    print("\n[2/3] Encoding images and text prompts...")
    image_embeddings = clip.encode_images(images, batch_size=args.batch_size)
    text_prompts = get_cifar100_prompts()
    text_embeddings = clip.encode_text(text_prompts)

    print(f"  Image embeddings: {image_embeddings.shape}")
    print(f"  Text embeddings:  {text_embeddings.shape}")

    # --- Evaluate ---
    print("\n[3/3] Computing zero-shot accuracy...")
    results = zero_shot_accuracy(image_embeddings, text_embeddings, labels, top_k=(1, 5))

    # Add metadata
    results["model"] = config.clip.model_name
    results["dataset"] = "CIFAR-100"
    results["num_images"] = len(images)
    results["num_classes"] = len(CIFAR100_CLASSES)

    # Save
    output_path = config.results_dir / "zero_shot_cifar100.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {output_path}")

    return results


if __name__ == "__main__":
    main()
