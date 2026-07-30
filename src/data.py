"""
CIFAR-10 loading with configurable augmentation strength.

Augmentation is ALSO a legitimate ablation factor, kept here as a config
option rather than hardcoded, so a future config could vary it directly.
Within any single ablation run, keep it fixed unless augmentation is the
specific thing that run is testing.
"""
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

CIFAR10_MEAN = [0.4914, 0.4822, 0.4465]
CIFAR10_STD = [0.2470, 0.2435, 0.2616]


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
