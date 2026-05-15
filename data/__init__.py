"""
Dataset loaders for CIFAR-100 (zero-shot evaluation) and EuroSAT (LoRA fine-tuning).

Both datasets are downloaded automatically via HuggingFace Datasets or torchvision.
Each loader returns PIL images + integer labels, keeping things simple and
compatible with both CLIP preprocessing and standard PyTorch DataLoaders.
"""

import torch
from torch.utils.data import Dataset, Subset, random_split
from torchvision.datasets import CIFAR100
from datasets import load_dataset
from PIL import Image
from pathlib import Path


# ---------------------------------------------------------------------------
# CIFAR-100: 100 fine-grained classes, 10k test images
# Used for zero-shot classification (no training on this dataset)
# ---------------------------------------------------------------------------

# CIFAR-100 fine-grained class names (official ordering)
CIFAR100_CLASSES = [
    "apple", "aquarium_fish", "baby", "bear", "beaver", "bed", "bee", "beetle",
    "bicycle", "bottle", "bowl", "boy", "bridge", "bus", "butterfly", "camel",
    "can", "castle", "caterpillar", "cattle", "chair", "chimpanzee", "clock",
    "cloud", "cockroach", "couch", "crab", "crocodile", "cup", "dinosaur",
    "dolphin", "elephant", "flatfish", "forest", "fox", "girl", "hamster",
    "house", "kangaroo", "keyboard", "lamp", "lawn_mower", "leopard", "lion",
    "lizard", "lobster", "man", "maple_tree", "motorcycle", "mountain", "mouse",
    "mushroom", "oak_tree", "orange", "orchid", "otter", "palm_tree", "pear",
    "pickup_truck", "pine_tree", "plain", "plate", "poppy", "porcupine",
    "possum", "rabbit", "raccoon", "ray", "road", "rocket", "rose", "sea",
    "seal", "shark", "shrew", "skunk", "skyscraper", "snail", "snake",
    "spider", "squirrel", "streetcar", "sunflower", "sweet_pepper", "table",
    "tank", "telephone", "television", "tiger", "tractor", "train", "trout",
    "tulip", "turtle", "wardrobe", "whale", "willow_tree", "wolf", "woman", "worm",
]


def get_cifar100_prompts(template: str = "a photo of a {}") -> list[str]:
    """Generate text prompts for zero-shot classification.

    Using a prompt template improves CLIP's zero-shot accuracy by ~2-5%
    compared to bare class names, because it matches CLIP's training
    distribution (captions, not single words).

    Args:
        template: Format string with a single {} placeholder.

    Returns:
        List of 100 prompt strings, one per class.
    """
    return [template.format(name.replace("_", " ")) for name in CIFAR100_CLASSES]


class CIFAR100Dataset(Dataset):
    """Wraps torchvision CIFAR-100 to yield (PIL_image, label) pairs."""

    def __init__(self, root: str = "./data_cache", split: str = "test"):
        is_train = (split == "train")
        self.dataset = CIFAR100(root=root, train=is_train, download=True)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        image, label = self.dataset[idx]
        # torchvision returns PIL images by default (no transform specified)
        return image, label


# ---------------------------------------------------------------------------
# EuroSAT: 27,000 satellite images across 10 land-use classes
# Used for LoRA fine-tuning of the vision encoder
# ---------------------------------------------------------------------------

EUROSAT_CLASSES = [
    "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
    "Pasture", "PermanentCrop", "Residential", "River", "SeaLake",
]

# Human-readable labels for text prompts
EUROSAT_LABELS = [
    "annual crop land", "forest", "herbaceous vegetation", "highway",
    "industrial area", "pasture", "permanent crop land",
    "residential area", "river", "sea or lake",
]


class EuroSATDataset(Dataset):
    """EuroSAT dataset loaded via HuggingFace Datasets.

    Downloads the dataset on first use (~90MB). Returns (PIL_image, label_index).
    """

    def __init__(self, split: str = "train"):
        """
        Args:
            split: "train" loads the full dataset (we split manually later).
        """
        self.dataset = load_dataset("blanchon/EuroSAT", split=split)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        image = item["image"]  # Already a PIL image from HF Datasets
        if image.mode != "RGB":
            image = image.convert("RGB")
        label = item["label"]
        return image, label


def get_eurosat_splits(train_ratio: float = 0.8, seed: int = 42) -> tuple[Subset, Subset]:
    """Load EuroSAT and split into train/validation sets.

    Args:
        train_ratio: Fraction of data used for training.
        seed: Random seed for reproducible splits.

    Returns:
        (train_subset, val_subset) — both are PyTorch Subsets.
    """
    full_dataset = EuroSATDataset(split="train")
    n_train = int(len(full_dataset) * train_ratio)
    n_val = len(full_dataset) - n_train

    generator = torch.Generator().manual_seed(seed)
    train_set, val_set = random_split(full_dataset, [n_train, n_val], generator=generator)

    print(f"[EuroSAT] Train: {len(train_set)} | Val: {len(val_set)}")
    return train_set, val_set


def get_eurosat_prompts(template: str = "a satellite photo of {}") -> list[str]:
    """Generate text prompts for EuroSAT zero-shot or contrastive training."""
    return [template.format(label) for label in EUROSAT_LABELS]
