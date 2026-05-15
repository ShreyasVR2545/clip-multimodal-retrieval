"""
Evaluate retrieval precision before and after LoRA fine-tuning.

Runs the same set of text queries against both the base CLIP index and the
fine-tuned index, then compares precision@5 to quantify the improvement.

Usage:
    python scripts/evaluate_retrieval.py [--device cuda]

Prerequisites:
    - Run build_index.py first (builds base CLIP index)
    - Run train_lora.py first (trains LoRA adapter)
"""

import sys
import json
import argparse
import random
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch
from transformers import CLIPModel, CLIPProcessor
from peft import PeftModel

from config import ProjectConfig
from models import CLIPWrapper
from data import (
    EuroSATDataset, EUROSAT_LABELS, get_eurosat_prompts,
    CIFAR100_CLASSES, CIFAR100Dataset,
)
from retrieval import ImageSearchEngine
from evaluation import precision_at_k, compare_retrieval


def evaluate_eurosat_retrieval(config: ProjectConfig, device: str):
    """Compare base vs fine-tuned CLIP on EuroSAT image retrieval."""

    print("\n" + "=" * 60)
    print("EUROSAT RETRIEVAL EVALUATION")
    print("=" * 60)

    # --- Load EuroSAT images for gallery + queries ---
    print("\n[1/5] Loading EuroSAT dataset...")
    dataset = EuroSATDataset(split="train")
    n_gallery = min(5000, len(dataset))
    n_queries = 500

    # Split: first n_gallery for index, last n_queries for evaluation
    random.seed(42)
    indices = list(range(len(dataset)))
    random.shuffle(indices)

    gallery_indices = indices[:n_gallery]
    query_indices = indices[n_gallery:n_gallery + n_queries]

    gallery_images, gallery_meta = [], []
    for idx in tqdm(gallery_indices, desc="Gallery"):
        img, label = dataset[idx]
        gallery_images.append(img)
        gallery_meta.append({"label": int(label), "class_name": EUROSAT_LABELS[label]})

    query_images, query_labels = [], []
    for idx in tqdm(query_indices, desc="Queries"):
        img, label = dataset[idx]
        query_images.append(img)
        query_labels.append(int(label))

    # --- Base CLIP retrieval ---
    print("\n[2/5] Building base CLIP index...")
    base_clip = CLIPWrapper(model_name=config.clip.model_name, device=device)
    base_engine = ImageSearchEngine(clip_model=base_clip, embedding_dim=base_clip.embedding_dim)
    base_engine.build_index(gallery_images, gallery_meta)

    # Query with text prompts for each class
    print("\n[3/5] Running base CLIP queries...")
    base_results = []
    for label in tqdm(query_labels, desc="Base queries"):
        prompt = f"a satellite photo of {EUROSAT_LABELS[label]}"
        results = base_engine.search(prompt, top_k=5)
        base_results.append(results)

    # --- Fine-tuned CLIP retrieval ---
    print("\n[4/5] Loading fine-tuned model and building index...")
    adapter_path = config.checkpoint_dir / "best_lora_adapter"

    if not adapter_path.exists():
        print(f"  ⚠ No adapter found at {adapter_path}. Run train_lora.py first.")
        print("  Skipping fine-tuned comparison.")
        return

    # Load base model + LoRA adapter
    base_model = CLIPModel.from_pretrained(config.clip.model_name)
    ft_model = PeftModel.from_pretrained(base_model, str(adapter_path))
    ft_model = ft_model.to(device).eval()

    # Create a wrapper that uses the fine-tuned model
    ft_clip = CLIPWrapper(model_name=config.clip.model_name, device=device)
    ft_clip.model = ft_model.base_model  # Swap in fine-tuned model

    ft_engine = ImageSearchEngine(clip_model=ft_clip, embedding_dim=ft_clip.embedding_dim)
    ft_engine.build_index(gallery_images, gallery_meta)

    print("\n[5/5] Running fine-tuned queries...")
    ft_results = []
    for label in tqdm(query_labels, desc="Fine-tuned queries"):
        prompt = f"a satellite photo of {EUROSAT_LABELS[label]}"
        results = ft_engine.search(prompt, top_k=5)
        ft_results.append(results)

    # --- Compare ---
    comparison = compare_retrieval(base_results, ft_results, query_labels, k=5)

    # Save results
    output_path = config.results_dir / "retrieval_comparison.json"
    with open(output_path, "w") as f:
        json.dump(comparison, f, indent=2, default=str)
    print(f"\nResults saved to {output_path}")

    return comparison


def main():
    parser = argparse.ArgumentParser(description="Evaluate retrieval precision")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    config = ProjectConfig()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    results = evaluate_eurosat_retrieval(config, device)


if __name__ == "__main__":
    main()
