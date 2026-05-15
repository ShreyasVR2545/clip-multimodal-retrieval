"""
Evaluation metrics for zero-shot classification and retrieval quality.

Provides:
    - Zero-shot top-k accuracy (for CIFAR-100 classification)
    - Precision@k for retrieval (measures if retrieved images match the query's intent)
    - Side-by-side comparison of base vs fine-tuned retrieval
"""

import numpy as np
import json
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm


def zero_shot_accuracy(
    image_embeddings: np.ndarray,
    text_embeddings: np.ndarray,
    labels: np.ndarray,
    top_k: tuple[int, ...] = (1, 5),
) -> dict[str, float]:
    """Compute zero-shot classification accuracy at multiple k values.

    Classification works by finding the text embedding (class prompt) most
    similar to each image embedding. No training is involved.

    Args:
        image_embeddings: (N, D) L2-normalized image vectors.
        text_embeddings: (C, D) L2-normalized text vectors, one per class.
        labels: (N,) ground-truth class indices.
        top_k: Tuple of k values to evaluate.

    Returns:
        Dict mapping "top_1_accuracy", "top_5_accuracy", etc. to float values.
    """
    # Cosine similarity matrix: (N, C)
    similarities = image_embeddings @ text_embeddings.T

    results = {}
    for k in top_k:
        # Get top-k predicted class indices for each image
        top_k_preds = np.argsort(similarities, axis=1)[:, -k:]  # Highest k scores
        # Check if true label is in the top-k predictions
        correct = sum(labels[i] in top_k_preds[i] for i in range(len(labels)))
        accuracy = correct / len(labels)
        results[f"top_{k}_accuracy"] = accuracy
        print(f"  Top-{k} Accuracy: {accuracy:.4f} ({correct}/{len(labels)})")

    return results


def precision_at_k(
    query_results: list[list[dict]],
    query_labels: list[int],
    k: int = 5,
) -> dict[str, float]:
    """Compute retrieval precision@k.

    For each query, checks how many of the top-k retrieved images share
    the same class label as the query.

    Args:
        query_results: List of search result lists (each from engine.search()).
                       Each result dict must have metadata["label"].
        query_labels: Ground-truth label for each query.
        k: Number of retrieved results to consider.

    Returns:
        Dict with mean precision@k and per-class breakdown.
    """
    precisions = []
    class_precisions = defaultdict(list)

    for results, true_label in zip(query_results, query_labels):
        top_k_results = results[:k]
        # Count how many retrieved images have the correct label
        relevant = sum(1 for r in top_k_results if r["metadata"].get("label") == true_label)
        p = relevant / k
        precisions.append(p)
        class_precisions[true_label].append(p)

    mean_precision = np.mean(precisions)
    per_class = {cls: np.mean(ps) for cls, ps in class_precisions.items()}

    return {
        f"precision_at_{k}": float(mean_precision),
        "per_class": per_class,
        "num_queries": len(precisions),
    }


def compare_retrieval(
    base_results: list[list[dict]],
    finetuned_results: list[list[dict]],
    query_labels: list[int],
    k: int = 5,
) -> dict:
    """Side-by-side comparison of base CLIP vs LoRA fine-tuned retrieval.

    Args:
        base_results: Search results from base CLIP.
        finetuned_results: Search results from fine-tuned CLIP.
        query_labels: Ground truth labels for queries.
        k: Precision cutoff.

    Returns:
        Comparison dict with both metrics and the delta.
    """
    base_metrics = precision_at_k(base_results, query_labels, k)
    ft_metrics = precision_at_k(finetuned_results, query_labels, k)

    improvement = ft_metrics[f"precision_at_{k}"] - base_metrics[f"precision_at_{k}"]

    comparison = {
        "base_clip": base_metrics,
        "finetuned_clip": ft_metrics,
        f"precision_at_{k}_improvement": float(improvement),
        f"relative_improvement_pct": float(improvement / max(base_metrics[f"precision_at_{k}"], 1e-8) * 100),
    }

    print(f"\n{'='*50}")
    print(f"Retrieval Comparison (Precision@{k})")
    print(f"{'='*50}")
    print(f"  Base CLIP:      {base_metrics[f'precision_at_{k}']:.4f}")
    print(f"  Fine-tuned:     {ft_metrics[f'precision_at_{k}']:.4f}")
    print(f"  Improvement:    {improvement:+.4f} ({comparison['relative_improvement_pct']:+.1f}%)")

    return comparison


def generate_report(results: dict, output_path: Path) -> None:
    """Save a comprehensive evaluation report as JSON.

    Args:
        results: Dict containing all metrics from the pipeline.
        output_path: Where to write the JSON report.
    """
    # Convert numpy types to Python native for JSON serialization
    def convert(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    clean_results = json.loads(json.dumps(results, default=convert))

    with open(output_path, "w") as f:
        json.dump(clean_results, f, indent=2)

    print(f"[Report] Saved to {output_path}")
