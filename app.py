"""
Gradio demo: CLIP-powered semantic image search with base/fine-tuned toggle.

Features:
    - Text box → top-5 retrieved images with similarity scores
    - Toggle between base CLIP and LoRA fine-tuned model
    - Real-time search across the indexed image gallery

Usage:
    python app.py [--share]   # --share creates a public URL
"""

import sys
import argparse
import gradio as gr
import numpy as np
from pathlib import Path
from PIL import Image

from config import ProjectConfig
from models import CLIPWrapper
from retrieval import ImageSearchEngine
from data import CIFAR100Dataset, CIFAR100_CLASSES, EuroSATDataset, EUROSAT_LABELS

# ---------------------------------------------------------------------------
# Global state (loaded once at startup)
# ---------------------------------------------------------------------------
config = ProjectConfig()
engines = {}        # {"base": ImageSearchEngine, "finetuned": ImageSearchEngine}
gallery_images = [] # PIL images for display
dataset_name = ""


def load_engines(device: str = None):
    """Load search engines for base and (optionally) fine-tuned CLIP."""
    global engines, gallery_images, dataset_name

    # --- Try loading pre-built indexes first ---
    base_index_dir = config.index_dir / "base_clip"

    if base_index_dir.exists():
        print("[App] Loading pre-built base CLIP index...")
        base_clip = CLIPWrapper(model_name=config.clip.model_name, device=device)
        engines["base"] = ImageSearchEngine.load(base_index_dir, clip_model=base_clip)

        # Load gallery images for display (we need to reconstruct these)
        # In production you'd store image paths in metadata; here we reload.
        print("[App] Reloading gallery images for display...")
        _load_gallery_images()
    else:
        # Build index on the fly from CIFAR-100
        print("[App] No pre-built index found. Building from CIFAR-100...")
        _build_default_gallery(device)

    # --- Try loading fine-tuned index ---
    ft_index_dir = config.index_dir / "finetuned_clip"
    adapter_path = config.checkpoint_dir / "best_lora_adapter"

    if ft_index_dir.exists():
        print("[App] Loading pre-built fine-tuned index...")
        ft_clip = CLIPWrapper(model_name=config.clip.model_name, device=device)
        engines["finetuned"] = ImageSearchEngine.load(ft_index_dir, clip_model=ft_clip)
    elif adapter_path.exists():
        print("[App] Fine-tuned adapter found but no index. Will build on first query.")
    else:
        print("[App] No fine-tuned model found. Only base CLIP available.")


def _load_gallery_images():
    """Reload gallery images from dataset based on stored metadata."""
    global gallery_images, dataset_name

    # Check metadata to determine source dataset
    if engines.get("base") and engines["base"].metadata:
        sample = engines["base"].metadata[0]
        if "class_name" in sample and sample["class_name"] in CIFAR100_CLASSES:
            dataset = CIFAR100Dataset(root=str(config.data.data_dir), split="train")
            dataset_name = "CIFAR-100"
            gallery_images = []
            for meta in engines["base"].metadata:
                idx = meta.get("gallery_index", 0)
                img, _ = dataset[idx]
                gallery_images.append(img)
            return

    # Fallback: empty gallery (search still works, just no image display)
    gallery_images = []


def _build_default_gallery(device: str = None, size: int = 2000):
    """Build a small gallery from CIFAR-100 for the demo."""
    global engines, gallery_images, dataset_name
    import random

    dataset = CIFAR100Dataset(root=str(config.data.data_dir), split="train")
    dataset_name = "CIFAR-100"

    indices = list(range(len(dataset)))
    random.seed(42)
    random.shuffle(indices)
    indices = indices[:size]

    images, metadata = [], []
    for idx in indices:
        img, label = dataset[idx]
        images.append(img)
        metadata.append({
            "label": int(label),
            "class_name": CIFAR100_CLASSES[label],
            "gallery_index": idx,
        })

    gallery_images = images

    clip = CLIPWrapper(model_name=config.clip.model_name, device=device)
    engine = ImageSearchEngine(clip_model=clip, embedding_dim=clip.embedding_dim)
    engine.build_index(images, metadata)
    engines["base"] = engine


# ---------------------------------------------------------------------------
# Search function (called by Gradio)
# ---------------------------------------------------------------------------

def search(query: str, model_type: str, top_k: int = 5):
    """Run a text-to-image search and return results for Gradio display.

    Args:
        query: Natural language search text.
        model_type: "Base CLIP" or "Fine-tuned (LoRA)".
        top_k: Number of results to return.

    Returns:
        List of (PIL_image, caption_string) tuples for gr.Gallery.
    """
    if not query.strip():
        return [], "Please enter a search query."

    engine_key = "finetuned" if "Fine-tuned" in model_type else "base"

    if engine_key not in engines:
        return [], f"⚠️ {model_type} model not available. Run training first."

    engine = engines[engine_key]
    results = engine.search(query, top_k=top_k)

    # Build gallery items: (image, label_with_score)
    gallery_items = []
    result_text = f"**Query:** {query}\n**Model:** {model_type}\n\n"

    for i, r in enumerate(results):
        score = r["score"]
        meta = r["metadata"]
        class_name = meta.get("class_name", "unknown")

        # Get the image from our cached gallery
        if r["index"] < len(gallery_images):
            img = gallery_images[r["index"]]
        else:
            img = Image.new("RGB", (224, 224), color="gray")

        caption = f"#{i+1} | {class_name} | Score: {score:.4f}"
        gallery_items.append((img, caption))
        result_text += f"**#{i+1}** — {class_name} (similarity: {score:.4f})\n"

    return gallery_items, result_text


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------

def build_interface() -> gr.Blocks:
    """Construct the Gradio Blocks interface."""

    available_models = ["Base CLIP"]
    if "finetuned" in engines:
        available_models.append("Fine-tuned (LoRA)")

    with gr.Blocks(
        title="CLIP Multimodal Retrieval",
        theme=gr.themes.Soft(),
    ) as demo:
        gr.Markdown(
            """
            # 🔍 CLIP Multimodal Retrieval System
            **Semantic image search powered by CLIP + FAISS**

            Type a natural language query and retrieve the most relevant images
            from the gallery. Toggle between base CLIP and LoRA fine-tuned models
            to see the effect of domain adaptation.
            """
        )

        with gr.Row():
            with gr.Column(scale=2):
                query_input = gr.Textbox(
                    label="Search Query",
                    placeholder="e.g., 'a red sports car', 'sunset over mountains'",
                    lines=1,
                )
                with gr.Row():
                    model_toggle = gr.Radio(
                        choices=available_models,
                        value="Base CLIP",
                        label="Model",
                    )
                    top_k_slider = gr.Slider(
                        minimum=1, maximum=20, value=5, step=1,
                        label="Top-K Results",
                    )
                search_btn = gr.Button("🔍 Search", variant="primary")

            with gr.Column(scale=1):
                gr.Markdown(
                    f"""
                    ### Gallery Info
                    - **Dataset:** {dataset_name or 'Loading...'}
                    - **Gallery size:** {len(gallery_images):,} images
                    - **Index type:** FAISS (exact cosine similarity)
                    - **Models loaded:** {', '.join(engines.keys())}
                    """
                )

        result_gallery = gr.Gallery(
            label="Retrieved Images",
            columns=5,
            height="auto",
            object_fit="contain",
        )
        result_text = gr.Markdown(label="Results")

        # Wire up events
        search_btn.click(
            fn=search,
            inputs=[query_input, model_toggle, top_k_slider],
            outputs=[result_gallery, result_text],
        )
        query_input.submit(
            fn=search,
            inputs=[query_input, model_toggle, top_k_slider],
            outputs=[result_gallery, result_text],
        )

        # Example queries
        gr.Examples(
            examples=[
                ["a photo of a cat", "Base CLIP", 5],
                ["red sports car on a highway", "Base CLIP", 5],
                ["colorful tropical fish underwater", "Base CLIP", 5],
                ["a large castle with towers", "Base CLIP", 5],
                ["butterfly on a flower", "Base CLIP", 5],
            ],
            inputs=[query_input, model_toggle, top_k_slider],
        )

    return demo


def main():
    parser = argparse.ArgumentParser(description="CLIP Retrieval Gradio Demo")
    parser.add_argument("--share", action="store_true", help="Create public URL")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    print("=" * 60)
    print("CLIP Multimodal Retrieval System — Gradio Demo")
    print("=" * 60)

    load_engines(device=args.device)
    demo = build_interface()
    demo.launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
