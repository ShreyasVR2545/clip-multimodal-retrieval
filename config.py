"""
Centralized configuration for the CLIP Multimodal Retrieval System.

All hyperparameters, paths, and model settings live here so experiments
are reproducible and easy to modify from a single location.
"""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class CLIPConfig:
    """Base CLIP model configuration."""
    model_name: str = "openai/clip-vit-base-patch32"
    embedding_dim: int = 512
    image_size: int = 224
    device: str = "cuda"  # Falls back to CPU automatically in model loader


@dataclass
class LoRAConfig:
    """LoRA fine-tuning hyperparameters.

    Conservative defaults chosen for the EuroSAT domain adaptation task:
    - rank=8 keeps adapter size small (~0.3M params vs 87M full model)
    - alpha=16 with rank=8 gives a scaling factor of 2.0
    - We target only the query/value projection layers in the vision encoder,
      which is the standard approach for CLIP vision adaptation.
    """
    rank: int = 8
    alpha: int = 16
    dropout: float = 0.1
    target_modules: list = field(default_factory=lambda: [
        "q_proj", "v_proj"  # Attention projections in vision transformer
    ])
    learning_rate: float = 1e-4
    batch_size: int = 64
    num_epochs: int = 10
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01


@dataclass
class FAISSConfig:
    """FAISS index configuration."""
    index_type: str = "flat_l2"  # Exact search; use "ivf" for >100k vectors
    nprobe: int = 10             # Only used with IVF indexes
    top_k: int = 5               # Default number of results to retrieve


@dataclass
class DataConfig:
    """Dataset paths and parameters."""
    data_dir: Path = Path("./data_cache")
    cifar100_split: str = "test"        # Evaluate on test set
    eurosat_train_ratio: float = 0.8    # 80/20 train/val split
    gallery_size: int = 5000            # Number of images in retrieval gallery
    num_workers: int = 4


@dataclass
class ProjectConfig:
    """Top-level config aggregating all sub-configs."""
    clip: CLIPConfig = field(default_factory=CLIPConfig)
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    faiss: FAISSConfig = field(default_factory=FAISSConfig)
    data: DataConfig = field(default_factory=DataConfig)

    # Output directories
    output_dir: Path = Path("./outputs")
    index_dir: Path = Path("./outputs/faiss_index")
    checkpoint_dir: Path = Path("./outputs/checkpoints")
    results_dir: Path = Path("./outputs/results")

    def __post_init__(self):
        """Create output directories on initialization."""
        for d in [self.output_dir, self.index_dir, self.checkpoint_dir, self.results_dir]:
            d.mkdir(parents=True, exist_ok=True)
