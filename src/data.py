"""
CIFAR-10 loading with configurable augmentation strength.

Augmentation is ALSO a legitimate ablation factor, kept here as a config
option rather than hardcoded, so a future config could vary it directly.
Within any single ablation run, keep it fixed unless augmentation is the
specific thing that run is testing.
"""
import hashlib
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

CIFAR10_MEAN = [0.4914, 0.4822, 0.4465]
CIFAR10_STD = [0.2470, 0.2435, 0.2616]
CIFAR10_CLASSES = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)
CIFAR10_COARSE_TARGETS = np.array([0, 0, 1, 1, 1, 1, 1, 1, 0, 0], dtype=np.int8)
DEFAULT_SPLIT_SEED = 20_260_731


class IndexedSubset(Dataset):
    """Apply a base dataset transform while retaining original CIFAR IDs."""

    def __init__(self, dataset: Dataset, indices: Sequence[int]):
        self.dataset = dataset
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        original_id = int(self.indices[position])
        image, target = self.dataset[original_id]
        return image, target, original_id


@dataclass(frozen=True)
class StudySplit:
    train_ids: np.ndarray
    validation_ids: np.ndarray
    seed: int
    fingerprint: str


@dataclass(frozen=True)
class StudyDataLoaders:
    train: DataLoader
    train_clean: DataLoader
    validation: DataLoader
    split: StudySplit


def get_transforms(aug_strength: str = "standard"):
    normalize = transforms.Normalize(mean=CIFAR10_MEAN, std=CIFAR10_STD)

    if aug_strength == "none":
        train_tf = transforms.Compose([transforms.ToTensor(), normalize])
    elif aug_strength == "standard":
        train_tf = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ])
    elif aug_strength == "strong":
        train_tf = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.TrivialAugmentWide(),
            transforms.ToTensor(),
            normalize,
        ])
    else:
        raise ValueError(f"Unknown aug_strength: {aug_strength!r}")

    test_tf = transforms.Compose([transforms.ToTensor(), normalize])
    return train_tf, test_tf


def get_dataloaders(config: dict, data_dir: str = "./data", seed: int = 0):
    train_tf, test_tf = get_transforms(config.get("aug_strength", "standard"))

    train_set = datasets.CIFAR10(data_dir, train=True, download=True, transform=train_tf)
    # Clean train evaluation must use the same deterministic transform as test.
    # Otherwise augmentation and dropout contaminate the generalization gap.
    train_eval_set = datasets.CIFAR10(
        data_dir, train=True, download=False, transform=test_tf
    )
    test_set = datasets.CIFAR10(data_dir, train=False, download=True, transform=test_tf)

    batch_size = config.get("batch_size", 128)
    num_workers = config.get("num_workers", 2)
    train_generator = torch.Generator().manual_seed(seed)
    train_eval_generator = torch.Generator().manual_seed(seed + 10_000)
    test_generator = torch.Generator().manual_seed(seed + 20_000)

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True,
        generator=train_generator,
    )
    train_eval_loader = DataLoader(
        train_eval_set, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
        generator=train_eval_generator,
    )
    test_loader = DataLoader(
        test_set, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
        generator=test_generator,
    )
    return train_loader, train_eval_loader, test_loader


def stratified_study_split(
    targets: Sequence[int],
    validation_per_class: int = 500,
    split_seed: int = DEFAULT_SPLIT_SEED,
) -> StudySplit:
    """Create the fixed 45k/5k split without consulting the test set."""
    targets_array = np.asarray(targets, dtype=np.int64)
    rng = np.random.default_rng(split_seed)
    train_ids = []
    validation_ids = []

    for class_id in range(len(CIFAR10_CLASSES)):
        class_ids = np.flatnonzero(targets_array == class_id)
        if len(class_ids) <= validation_per_class:
            raise ValueError(
                f"class {class_id} has {len(class_ids)} examples; "
                f"cannot reserve {validation_per_class}"
            )
        shuffled = rng.permutation(class_ids)
        validation_ids.extend(shuffled[:validation_per_class])
        train_ids.extend(shuffled[validation_per_class:])

    train_array = np.sort(np.asarray(train_ids, dtype=np.int64))
    validation_array = np.sort(np.asarray(validation_ids, dtype=np.int64))
    digest = hashlib.sha256()
    digest.update(str(split_seed).encode("ascii"))
    digest.update(train_array.tobytes())
    digest.update(validation_array.tobytes())

    return StudySplit(
        train_ids=train_array,
        validation_ids=validation_array,
        seed=split_seed,
        fingerprint=digest.hexdigest(),
    )


def _loader(
    dataset,
    config: dict,
    *,
    shuffle: bool,
    seed: int,
    drop_last: bool = False,
    batch_size: int | None = None,
):
    return DataLoader(
        dataset,
        batch_size=batch_size or config.get("batch_size", 128),
        shuffle=shuffle,
        num_workers=config.get("num_workers", 2),
        pin_memory=True,
        drop_last=drop_last,
        generator=torch.Generator().manual_seed(seed),
    )


def get_study_dataloaders(
    config: dict,
    data_dir: str = "./data",
    seed: int = 0,
    split_seed: int = DEFAULT_SPLIT_SEED,
) -> StudyDataLoaders:
    """Load only train and validation data for the frozen v2 study."""
    train_tf, clean_tf = get_transforms(config.get("aug_strength", "standard"))
    augmented = datasets.CIFAR10(
        data_dir, train=True, download=True, transform=train_tf
    )
    clean = datasets.CIFAR10(
        data_dir, train=True, download=False, transform=clean_tf
    )
    split = stratified_study_split(augmented.targets, split_seed=split_seed)

    return StudyDataLoaders(
        train=_loader(
            IndexedSubset(augmented, split.train_ids),
            config,
            shuffle=True,
            seed=seed,
            drop_last=True,
        ),
        train_clean=_loader(
            IndexedSubset(clean, split.train_ids),
            config,
            shuffle=False,
            seed=seed + 10_000,
            batch_size=config.get("eval_batch_size", 512),
        ),
        validation=_loader(
            IndexedSubset(clean, split.validation_ids),
            config,
            shuffle=False,
            seed=seed + 20_000,
            batch_size=config.get("eval_batch_size", 512),
        ),
        split=split,
    )


def get_study_test_loader(
    config: dict,
    data_dir: str = "./data",
    seed: int = 0,
):
    """Load the official test set only at the frozen study's final step."""
    _, clean_tf = get_transforms(config.get("aug_strength", "standard"))
    test_set = datasets.CIFAR10(
        data_dir, train=False, download=True, transform=clean_tf
    )
    return _loader(
        IndexedSubset(test_set, np.arange(len(test_set), dtype=np.int64)),
        config,
        shuffle=False,
        seed=seed + 30_000,
        batch_size=config.get("eval_batch_size", 512),
    )
