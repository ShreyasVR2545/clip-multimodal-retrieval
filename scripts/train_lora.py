"""
Fine-tune CLIP's vision encoder on EuroSAT using LoRA adapters.

This adapts CLIP's visual representations to satellite imagery while keeping
the text encoder frozen. Only ~0.3M parameters are trained (vs 87M full model).

Usage:
    python scripts/train_lora.py [--epochs 10] [--lr 1e-4] [--device cuda]

After training, the adapter weights are saved separately (~1.2MB vs ~340MB full model).
"""

import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from transformers import CLIPModel, CLIPProcessor

from config import ProjectConfig, LoRAConfig
from data import get_eurosat_splits, EUROSAT_LABELS, get_eurosat_prompts
from models.lora_finetune import apply_lora, train_lora


def main():
    parser = argparse.ArgumentParser(description="LoRA fine-tuning on EuroSAT")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    config = ProjectConfig()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    # Override config with CLI args
    lora_config = LoRAConfig(
        rank=args.rank,
        learning_rate=args.lr,
        batch_size=args.batch_size,
        num_epochs=args.epochs,
    )

    # --- Load base CLIP model ---
    print("[1/4] Loading CLIP model...")
    model = CLIPModel.from_pretrained(config.clip.model_name)
    processor = CLIPProcessor.from_pretrained(config.clip.model_name)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Base model parameters: {total_params:,}")

    # --- Apply LoRA adapters ---
    print("\n[2/4] Applying LoRA adapters to vision encoder...")
    model = apply_lora(model, lora_config)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable parameters: {trainable:,} ({trainable/total_params:.2%} of total)")

    # --- Load dataset ---
    print("\n[3/4] Loading EuroSAT dataset...")
    train_set, val_set = get_eurosat_splits(train_ratio=config.data.eurosat_train_ratio)

    # --- Train ---
    print(f"\n[4/4] Training for {lora_config.num_epochs} epochs...")
    print(f"  LR: {lora_config.learning_rate} | Batch: {lora_config.batch_size} | "
          f"Rank: {lora_config.rank} | Alpha: {lora_config.alpha}")

    results = train_lora(
        model=model,
        processor=processor,
        train_dataset=train_set,
        val_dataset=val_set,
        class_names=EUROSAT_LABELS,
        lora_config=lora_config,
        output_dir=config.checkpoint_dir,
        device=device,
    )

    # --- Summary ---
    print("\n" + "=" * 60)
    print("TRAINING SUMMARY")
    print("=" * 60)
    print(f"  Best validation accuracy: {results['best_val_accuracy']:.2%}")
    print(f"  Training time:            {results['training_time_seconds']:.1f}s")
    print(f"  Trainable params:         {results['trainable_params']:,}")
    print(f"  Total params:             {results['total_params']:,}")
    print(f"  Parameter efficiency:     {results['trainable_ratio']:.4%}")
    print(f"  Checkpoint saved to:      {config.checkpoint_dir / 'best_lora_adapter'}")


if __name__ == "__main__":
    main()
