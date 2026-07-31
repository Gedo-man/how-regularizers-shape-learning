"""Pre-specified CIFAR-10 corruptions in unnormalized pixel space."""

import torch
from torchvision.transforms.functional import gaussian_blur

from data import CIFAR10_MEAN, CIFAR10_STD


def _channel_tensor(values, images):
    return torch.as_tensor(values, dtype=images.dtype, device=images.device)[
        None, :, None, None
    ]


def denormalize(images):
    return images * _channel_tensor(CIFAR10_STD, images) + _channel_tensor(
        CIFAR10_MEAN, images
    )


def normalize(images):
    return (images - _channel_tensor(CIFAR10_MEAN, images)) / _channel_tensor(
        CIFAR10_STD, images
    )


def apply_corruption(images, name, seed=0):
    pixels = denormalize(images).clamp(0.0, 1.0)
    if name == "gaussian_noise":
        generator = torch.Generator(device=images.device).manual_seed(seed)
        noise = torch.randn(
            pixels.shape,
            dtype=pixels.dtype,
            device=pixels.device,
            generator=generator,
        )
        corrupted = pixels + 0.10 * noise
    elif name == "gaussian_blur":
        corrupted = gaussian_blur(pixels, kernel_size=[5, 5], sigma=[1.0, 1.0])
    elif name == "brightness":
        corrupted = pixels + 0.15
    else:
        raise ValueError(f"unknown corruption: {name!r}")
    return normalize(corrupted.clamp(0.0, 1.0))
