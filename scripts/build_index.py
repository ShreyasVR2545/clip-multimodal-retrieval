"""
Build a FAISS search index over an image gallery.

Uses CIFAR-100 train split as the gallery (~50k images; we sample 5k by default).
Each image is encoded with CLIP's vision encoder and stored in a FAISS flat index.

Usage:
    python scripts/build_index.py [--gallery-size 5000] [--device cuda]
"""

import sys
import argparse
import random
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import ProjectConfig
from models import CLIPWrapper
from data import CIFAR100Dataset, CIFAR100_CLASSES
from retrieval import ImageSearchEngine


def main():
    parser = argparse.ArgumentParser(description="Build FAISS image search index")
    parser.add_argument("--gallery-size", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    config = ProjectConfig()

    # --- Load model ---
    clip = CLIPWrapper(
        model_name=config.clip.model_name,
        device=args.device or ("cuda" if __import__("torch").cuda.is_available() else "cpu"),
    )

    # --- Load gallery images ---
    print(f"\n[1/3] Loading gallery ({args.gallery_size} images from CIFAR-100 train)...")
    dataset = CIFAR100Dataset(root=str(config.data.data_dir), split="train")

    # Sample a subset for the gallery
    indices = list(range(len(dataset)))
    random.seed(42)
    random.shuffle(indices)
    indices = indices[:args.gallery_size]

    images, metadata = [], []
    for idx in tqdm(indices, desc="Loading gallery"):
        img, label = dataset[idx]
        images.append(img)
        metadata.append({
            "label": int(label),
            "class_name": CIFAR100_CLASSES[label],
            "gallery_index": idx,
        })

    # --- Build index ---
    print(f"\n[2/3] Encoding {len(images)} images with CLIP...")
    engine = ImageSearchEngine(clip_model=clip, embedding_dim=clip.embedding_dim)
    engine.build_index(images, metadata, batch_size=args.batch_size)

    # --- Save ---
    print(f"\n[3/3] Saving index...")
    engine.save(config.index_dir / "base_clip")
    print(f"Index saved to {config.index_dir / 'base_clip'}")

    # Quick sanity check: search for "a photo of a cat"
    print("\n--- Sanity Check ---")
    results = engine.search("a photo of a cat", top_k=5)
    for i, r in enumerate(results):
        print(f"  #{i+1}: {r['metadata']['class_name']} (score: {r['score']:.4f})")

    return engine


if __name__ == "__main__":
    main()
