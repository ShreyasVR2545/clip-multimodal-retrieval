"""
FAISS-powered semantic image search engine.

Architecture:
    1. Offline: Encode a gallery of images into CLIP embeddings → store in FAISS index.
    2. Online:  Encode a text query → search FAISS for nearest image embeddings.

We use FAISS IndexFlatIP (inner product) because our embeddings are L2-normalized,
so inner product == cosine similarity. For galleries >100k images, switch to
IndexIVFFlat for approximate (but much faster) search.
"""

import faiss
import numpy as np
import json
import pickle
from pathlib import Path
from PIL import Image
from typing import Optional


class ImageSearchEngine:
    """Semantic image search using CLIP embeddings + FAISS.

    Usage:
        engine = ImageSearchEngine(clip_model)
        engine.build_index(images, metadata)  # One-time indexing
        engine.save("./index_dir")

        # Later...
        engine = ImageSearchEngine.load("./index_dir", clip_model)
        results = engine.search("a dog playing in snow", top_k=5)
    """

    def __init__(self, clip_model=None, embedding_dim: int = 512):
        """
        Args:
            clip_model: A CLIPWrapper instance (needed for encoding queries).
            embedding_dim: Dimensionality of CLIP embeddings.
        """
        self.clip_model = clip_model
        self.embedding_dim = embedding_dim
        self.index: Optional[faiss.IndexFlatIP] = None
        self.metadata: list[dict] = []  # Per-image metadata (labels, paths, etc.)
        self.embeddings: Optional[np.ndarray] = None

    def build_index(self, images: list[Image.Image], metadata: list[dict] = None,
                    batch_size: int = 64) -> None:
        """Encode images and build the FAISS index.

        Args:
            images: Gallery of PIL images to index.
            metadata: Optional list of dicts with per-image info (label, path, etc.).
                      Must be same length as images.
            batch_size: Encoding batch size.
        """
        print(f"[SearchEngine] Encoding {len(images)} images...")
        self.embeddings = self.clip_model.encode_images(images, batch_size=batch_size)

        # Build FAISS index (inner product on L2-normalized vectors = cosine sim)
        self.index = faiss.IndexFlatIP(self.embedding_dim)
        self.index.add(self.embeddings.astype(np.float32))

        self.metadata = metadata or [{"index": i} for i in range(len(images))]
        print(f"[SearchEngine] Index built: {self.index.ntotal} vectors")

    def build_index_from_embeddings(self, embeddings: np.ndarray,
                                     metadata: list[dict] = None) -> None:
        """Build index from precomputed embeddings (skip encoding step).

        Useful when comparing base vs fine-tuned embeddings on the same images.
        """
        self.embeddings = embeddings.astype(np.float32)
        self.index = faiss.IndexFlatIP(self.embedding_dim)
        self.index.add(self.embeddings)
        self.metadata = metadata or [{"index": i} for i in range(len(embeddings))]

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        """Search the gallery with a text query.

        Args:
            query: Natural language search string.
            top_k: Number of results to return.

        Returns:
            List of dicts, each containing:
                - score: cosine similarity (higher = more relevant)
                - metadata: the stored metadata for that image
                - index: position in the original gallery
        """
        if self.index is None:
            raise RuntimeError("Index not built. Call build_index() first.")

        # Encode the text query into CLIP's shared embedding space
        query_embedding = self.clip_model.encode_text(query).astype(np.float32)

        # FAISS search returns (distances, indices)
        scores, indices = self.index.search(query_embedding, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:  # FAISS returns -1 for missing results
                continue
            results.append({
                "score": float(score),
                "index": int(idx),
                "metadata": self.metadata[idx],
            })

        return results

    def search_by_image(self, image: Image.Image, top_k: int = 5) -> list[dict]:
        """Search the gallery with an image query (image-to-image retrieval)."""
        if self.index is None:
            raise RuntimeError("Index not built. Call build_index() first.")

        query_embedding = self.clip_model.encode_images([image]).astype(np.float32)
        scores, indices = self.index.search(query_embedding, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            results.append({
                "score": float(score),
                "index": int(idx),
                "metadata": self.metadata[idx],
            })
        return results

    def save(self, directory: str | Path) -> None:
        """Persist the FAISS index and metadata to disk."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self.index, str(directory / "faiss.index"))
        np.save(directory / "embeddings.npy", self.embeddings)
        with open(directory / "metadata.pkl", "wb") as f:
            pickle.dump(self.metadata, f)
        print(f"[SearchEngine] Saved index to {directory}")

    @classmethod
    def load(cls, directory: str | Path, clip_model=None) -> "ImageSearchEngine":
        """Load a previously saved index from disk."""
        directory = Path(directory)

        embeddings = np.load(directory / "embeddings.npy")
        engine = cls(clip_model=clip_model, embedding_dim=embeddings.shape[1])
        engine.index = faiss.read_index(str(directory / "faiss.index"))
        engine.embeddings = embeddings

        with open(directory / "metadata.pkl", "rb") as f:
            engine.metadata = pickle.load(f)

        print(f"[SearchEngine] Loaded index: {engine.index.ntotal} vectors")
        return engine
