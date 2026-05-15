"""
LoRA fine-tuning for CLIP's vision encoder using HuggingFace PEFT.

Strategy:
    We freeze the full CLIP model and attach low-rank adapters only to the
    vision encoder's attention layers (q_proj, v_proj). This adapts CLIP's
    visual representations to a target domain (e.g., satellite imagery) while
    keeping the text encoder frozen — so text prompts still work normally.

Training objective:
    We use CLIP's contrastive loss (image-text matching) with domain-specific
    class labels as text prompts: "a satellite photo of {class_name}".
    This preserves CLIP's multimodal alignment while specializing the vision features.
"""

import time
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from transformers import CLIPModel, CLIPProcessor, get_linear_schedule_with_warmup
from peft import get_peft_model, LoraConfig, TaskType
from pathlib import Path
from dataclasses import asdict

from config import LoRAConfig


def _to_tensor(output) -> torch.Tensor:
    """Extract a raw tensor from a model output (handles output dataclasses)."""
    if isinstance(output, torch.Tensor):
        return output
    for attr in ("image_embeds", "text_embeds", "pooler_output", "last_hidden_state"):
        if hasattr(output, attr) and getattr(output, attr) is not None:
            val = getattr(output, attr)
            if isinstance(val, torch.Tensor):
                return val[:, 0, :] if val.dim() == 3 else val
    return output[0] if hasattr(output, "__getitem__") else output


def apply_lora(model: CLIPModel, lora_config: LoRAConfig) -> CLIPModel:
    """Attach LoRA adapters to CLIP's vision encoder.

    Only the vision encoder's q_proj and v_proj layers get adapters.
    Everything else (text encoder, projection heads) stays frozen.

    Args:
        model: A loaded CLIPModel instance.
        lora_config: LoRA hyperparameters.

    Returns:
        The same model, now wrapped with PEFT adapters.
    """
    # Freeze everything first
    for param in model.parameters():
        param.requires_grad = False

    # Configure LoRA for the vision encoder only
    peft_config = LoraConfig(
        r=lora_config.rank,
        lora_alpha=lora_config.alpha,
        lora_dropout=lora_config.dropout,
        target_modules=lora_config.target_modules,
        bias="none",
        modules_to_save=None,  # Don't save any full modules
    )

    # Apply LoRA — PEFT will find matching layers in the vision encoder
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()  # Log adapter size

    return model


def clip_contrastive_loss(image_embeds: torch.Tensor, text_embeds: torch.Tensor,
                          temperature: float = 0.07) -> torch.Tensor:
    """Symmetric contrastive loss (InfoNCE) matching CLIP's training objective.

    For a batch of N (image, text) pairs, the loss encourages:
    - image_i to be similar to text_i (positive pair)
    - image_i to be dissimilar to text_j for j != i (negative pairs)

    Args:
        image_embeds: (N, D) L2-normalized image embeddings.
        text_embeds: (N, D) L2-normalized text embeddings.
        temperature: Scaling factor (lower = sharper distribution).

    Returns:
        Scalar loss value.
    """
    # Cosine similarity matrix scaled by temperature
    logits = (image_embeds @ text_embeds.T) / temperature
    # Labels: diagonal entries are the correct matches
    labels = torch.arange(len(logits), device=logits.device)
    # Symmetric loss: image→text and text→image
    loss_i2t = nn.functional.cross_entropy(logits, labels)
    loss_t2i = nn.functional.cross_entropy(logits.T, labels)
    return (loss_i2t + loss_t2i) / 2


def train_lora(
    model: CLIPModel,
    processor: CLIPProcessor,
    train_dataset,
    val_dataset,
    class_names: list[str],
    lora_config: LoRAConfig,
    output_dir: Path,
    device: str = "cuda",
) -> dict:
    """Full LoRA fine-tuning loop.

    Args:
        model: CLIPModel with LoRA adapters already applied.
        processor: CLIPProcessor for image/text preprocessing.
        train_dataset: PyTorch Dataset yielding (PIL_image, label_index) tuples.
        val_dataset: Validation dataset (same format).
        class_names: List of class name strings for text prompts.
        lora_config: Training hyperparameters.
        output_dir: Where to save checkpoints and logs.
        device: "cuda" or "cpu".

    Returns:
        Dictionary with training metrics (losses, accuracies, timing).
    """
    model = model.to(device)

    # Build text prompts from class names (these stay fixed during training)
    text_prompts = [f"a satellite photo of {name}" for name in class_names]

    # Precompute text embeddings once (text encoder is frozen)
    with torch.no_grad():
        text_inputs = processor(text=text_prompts, return_tensors="pt", padding=True, truncation=True)
        text_inputs = {k: v.to(device) for k, v in text_inputs.items()}
        # We need to access the base model's text features through PEFT wrapper
        base_model = model.base_model if hasattr(model, 'base_model') else model
        all_text_embeds = _to_tensor(base_model.get_text_features(**text_inputs))
        all_text_embeds = all_text_embeds / all_text_embeds.norm(dim=-1, keepdim=True)

    # Collate function: process images and return with labels
    def collate_fn(batch):
        images, labels = zip(*batch)
        pixel_values = processor(images=list(images), return_tensors="pt")["pixel_values"]
        return pixel_values, torch.tensor(labels)

    train_loader = DataLoader(
        train_dataset, batch_size=lora_config.batch_size,
        shuffle=True, num_workers=0, collate_fn=collate_fn, pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=lora_config.batch_size,
        shuffle=False, num_workers=0, collate_fn=collate_fn, pin_memory=True,
    )

    # Optimizer: only LoRA parameters (the rest are frozen)
    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lora_config.learning_rate,
        weight_decay=lora_config.weight_decay,
    )
    total_steps = len(train_loader) * lora_config.num_epochs
    warmup_steps = int(total_steps * lora_config.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    # --- Training loop ---
    history = {"train_loss": [], "val_loss": [], "val_accuracy": []}
    best_val_acc = 0.0
    start_time = time.time()

    for epoch in range(lora_config.num_epochs):
        model.train()
        epoch_loss = 0.0

        for pixel_values, labels in train_loader:
            pixel_values = pixel_values.to(device)
            labels = labels.to(device)

            # Forward pass through vision encoder (with LoRA adapters)
            image_embeds = _to_tensor(model.base_model.get_image_features(pixel_values=pixel_values))
            image_embeds = image_embeds / image_embeds.norm(dim=-1, keepdim=True)

            # Gather text embeddings for this batch's labels
            batch_text_embeds = all_text_embeds[labels]

            # Contrastive loss
            loss = clip_contrastive_loss(image_embeds, batch_text_embeds)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            epoch_loss += loss.item()

        avg_train_loss = epoch_loss / len(train_loader)

        # --- Validation ---
        val_loss, val_acc = evaluate(model, val_loader, all_text_embeds, device)

        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_acc)

        print(f"  Epoch {epoch+1}/{lora_config.num_epochs} | "
              f"Train Loss: {avg_train_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2%}")

        # Save best checkpoint
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_path = output_dir / "best_lora_adapter"
            model.save_pretrained(save_path)
            print(f"  → Saved best model (val_acc={val_acc:.2%})")

    training_time = time.time() - start_time

    # Compile results
    results = {
        "best_val_accuracy": best_val_acc,
        "training_time_seconds": training_time,
        "total_params": sum(p.numel() for p in model.parameters()),
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "trainable_ratio": sum(p.numel() for p in model.parameters() if p.requires_grad)
                          / sum(p.numel() for p in model.parameters()),
        "lora_config": asdict(lora_config),
        "history": history,
    }

    # Save results to JSON
    with open(output_dir / "training_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n[Training Complete] {training_time:.1f}s | Best Val Acc: {best_val_acc:.2%}")
    return results


@torch.no_grad()
def evaluate(model, dataloader, all_text_embeds, device) -> tuple[float, float]:
    """Evaluate model: compute loss and zero-shot classification accuracy.

    Classification works by comparing each image's embedding to all class
    text embeddings and picking the most similar one (nearest neighbor).
    """
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    for pixel_values, labels in dataloader:
        pixel_values = pixel_values.to(device)
        labels = labels.to(device)

        image_embeds = _to_tensor(model.base_model.get_image_features(pixel_values=pixel_values))
        image_embeds = image_embeds / image_embeds.norm(dim=-1, keepdim=True)

        # Loss
        batch_text_embeds = all_text_embeds[labels]
        loss = clip_contrastive_loss(image_embeds, batch_text_embeds)
        total_loss += loss.item()

        # Accuracy: classify by max similarity to any class text embedding
        similarities = image_embeds @ all_text_embeds.T
        predictions = similarities.argmax(dim=-1)
        correct += (predictions == labels).sum().item()
        total += len(labels)

    return total_loss / len(dataloader), correct / total
