"""
CLIP model wrapper providing a clean interface for encoding images and text.

Handles device placement, preprocessing, and normalization so downstream
code can work with simple numpy arrays and PIL images.
"""

import torch
import numpy as np
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
from typing import Union


class CLIPWrapper:
    """Thin wrapper around HuggingFace's CLIP model.

    Provides:
        - encode_images(): PIL/tensor → L2-normalized embedding vectors
        - encode_text(): string(s) → L2-normalized embedding vectors
        - compute_similarity(): cosine similarity between image and text sets

    All outputs are numpy arrays for easy interop with FAISS and sklearn.
    """

    def __init__(self, model_name: str = "openai/clip-vit-base-patch32", device: str = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[CLIPWrapper] Loading {model_name} on {self.device}")

        self.model = CLIPModel.from_pretrained(model_name).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model.eval()

        # Store config for external access
        self.model_name = model_name
        self.embedding_dim = self.model.config.projection_dim

    @torch.no_grad()
    def encode_images(self, images: list[Image.Image], batch_size: int = 64) -> np.ndarray:
        """Encode a list of PIL images into normalized embedding vectors.

        Args:
            images: List of PIL Image objects.
            batch_size: Number of images to process at once (controls GPU memory).

        Returns:
            np.ndarray of shape (N, embedding_dim) with L2-normalized rows.
        """
        all_embeddings = []

        for i in range(0, len(images), batch_size):
            batch = images[i : i + batch_size]
            inputs = self.processor(images=batch, return_tensors="pt", padding=True)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            embeddings = self.model.get_image_features(**inputs)
            # Some transformers versions return an output object instead of a tensor
            embeddings = self._to_tensor(embeddings)
            # L2 normalize so dot product == cosine similarity
            embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)
            all_embeddings.append(embeddings.cpu().numpy())

        return np.concatenate(all_embeddings, axis=0)

    @torch.no_grad()
    def encode_text(self, texts: Union[str, list[str]]) -> np.ndarray:
        """Encode text string(s) into normalized embedding vectors.

        Args:
            texts: A single string or list of strings.

        Returns:
            np.ndarray of shape (N, embedding_dim) with L2-normalized rows.
        """
        if isinstance(texts, str):
            texts = [texts]

        inputs = self.processor(text=texts, return_tensors="pt", padding=True, truncation=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        embeddings = self.model.get_text_features(**inputs)
        embeddings = self._to_tensor(embeddings)
        embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)
        return embeddings.cpu().numpy()

    @torch.no_grad()
    def compute_similarity(self, images: list[Image.Image], texts: list[str]) -> np.ndarray:
        """Compute cosine similarity matrix between images and texts.

        Args:
            images: List of PIL images.
            texts: List of text strings.

        Returns:
            np.ndarray of shape (num_images, num_texts) with similarity scores in [0, 1].
        """
        image_embeds = self.encode_images(images)
        text_embeds = self.encode_text(texts)
        # Both are L2-normalized, so dot product gives cosine similarity
        return image_embeds @ text_embeds.T

    def get_vision_model(self):
        """Return the raw vision encoder (useful for LoRA targeting)."""
        return self.model.vision_model

    @staticmethod
    def _to_tensor(output) -> torch.Tensor:
        """Extract a raw tensor from a model output.

        Newer transformers versions may return a dataclass (e.g.
        BaseModelOutputWithPooling) instead of a plain tensor from
        get_image_features / get_text_features. This handles both cases.
        """
        if isinstance(output, torch.Tensor):
            return output
        # HuggingFace output objects: try common attribute names
        for attr in ("image_embeds", "text_embeds", "pooler_output", "last_hidden_state"):
            if hasattr(output, attr) and getattr(output, attr) is not None:
                val = getattr(output, attr)
                if isinstance(val, torch.Tensor):
                    # pooler_output / last_hidden_state may be 3-D; take CLS token
                    if val.dim() == 3:
                        return val[:, 0, :]
                    return val
        # Last resort: index into the object (tuple-like)
        return output[0] if hasattr(output, "__getitem__") else output

    @property
    def total_params(self) -> int:
        """Total parameter count of the full CLIP model."""
        return sum(p.numel() for p in self.model.parameters())

    @property
    def trainable_params(self) -> int:
        """Count of parameters with requires_grad=True."""
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)
