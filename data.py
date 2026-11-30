"""Fashion-MNIST data loading and seeded bootstrap sampling (ROADMAP T1.1, T1.2)."""

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

import config


def get_transform() -> transforms.Compose:
    """Shared preprocessing applied identically to all 6 models (SPEC 3, D5)."""
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((config.NORM_MEAN,), (config.NORM_STD,)),
        ]
    )


def load_fashion_mnist(
    data_dir: str | Path = "./data",
) -> Tuple[datasets.FashionMNIST, datasets.FashionMNIST]:
    """Load the official 60,000 train / 10,000 test Fashion-MNIST split."""
    transform = get_transform()
    train_dataset = datasets.FashionMNIST(
        root=str(data_dir), train=True, download=True, transform=transform
    )
    test_dataset = datasets.FashionMNIST(
        root=str(data_dir), train=False, download=True, transform=transform
    )
    assert len(train_dataset) == config.N_TRAIN, (
        f"Expected {config.N_TRAIN} train samples, got {len(train_dataset)}"
    )
    assert len(test_dataset) == config.N_TEST, (
        f"Expected {config.N_TEST} test samples, got {len(test_dataset)}"
    )
    return train_dataset, test_dataset


def make_bootstrap_indices(n_samples: int, bootstrap_seed: int) -> np.ndarray:
    """Draw n_samples indices with replacement using an isolated seeded RNG (SPEC D3)."""
    rng = np.random.default_rng(bootstrap_seed)
    return rng.integers(0, n_samples, size=n_samples, dtype=np.int64)


def save_bootstrap_indices(
    indices: np.ndarray, out_dir: str | Path, model_id: str
) -> Path:
    """Save bootstrap sample indices as bootstrap_idx_<model_id>.npy."""
    out_path = Path(out_dir) / f"bootstrap_idx_{model_id}.npy"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, np.asarray(indices, dtype=np.int64))
    return out_path


def get_train_loader(
    train_dataset: datasets.FashionMNIST,
    seed: int,
    batch_size: int = config.BATCH_SIZE,
    bootstrap_indices: Optional[np.ndarray] = None,
    num_workers: int = 0,
) -> DataLoader:
    """Create a deterministically shuffled training DataLoader tied to `seed`."""
    dataset = (
        Subset(train_dataset, bootstrap_indices.tolist())
        if bootstrap_indices is not None
        else train_dataset
    )
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def get_test_loader(
    test_dataset: datasets.FashionMNIST,
    batch_size: int = config.EVAL_BATCH_SIZE,
    num_workers: int = 0,
) -> DataLoader:
    """Create the test DataLoader with shuffle=False to preserve original test order."""
    return DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def get_test_labels(test_dataset: datasets.FashionMNIST) -> np.ndarray:
    """Extract test labels in original test-set order as int64 array of shape (10000,)."""
    labels = np.asarray(test_dataset.targets, dtype=np.int64)
    assert labels.shape == (config.N_TEST,), f"Unexpected labels shape: {labels.shape}"
    return labels
