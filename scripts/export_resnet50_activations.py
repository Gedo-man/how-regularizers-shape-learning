#!/usr/bin/env python3
"""Export browser-sized activation tensors from frozen TorchVision ResNet-50."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.models import ResNet50_Weights, resnet50
from torchvision.models.resnet import Bottleneck
from torchvision.transforms import CenterCrop, Compose, Resize


ROOT = Path(__file__).resolve().parents[1]
IMAGE_DIR = ROOT / "portfolio" / "lab" / "assets" / "resnet50-images"
OUTPUT_DIR = ROOT / "portfolio" / "lab" / "data" / "resnet50-activations"

IMAGES = [
    {
        "id": "airliner",
        "file": "airliner.jpg",
        "object": "MD-9 airliner",
        "source": "https://commons.wikimedia.org/wiki/File:Md_9_airliner_at_Seattle_Tacoma_airport.jpg",
        "license": "Public domain",
    },
    {
        "id": "golden-retriever",
        "file": "golden-retriever.jpg",
        "object": "Golden retriever",
        "source": "https://commons.wikimedia.org/wiki/File:Golden_Retriever.jpg",
        "license": "Public domain",
    },
    {
        "id": "sports-car",
        "file": "sports-car.jpg",
        "object": "Ferrari F40",
        "source": "https://commons.wikimedia.org/wiki/File:Ferrari_F40_pic1.JPG",
        "license": "CC0 1.0",
    },
    {
        "id": "sunflower",
        "file": "sunflower.jpg",
        "object": "Sunflower",
        "source": "https://commons.wikimedia.org/wiki/File:Sunflower_Public_Domain.jpg",
        "license": "CC0 1.0",
    },
    {
        "id": "tabby-cat",
        "file": "tabby-cat.jpg",
        "object": "Tabby cat",
        "source": "https://commons.wikimedia.org/wiki/File:Tabby-cat.jpg",
        "license": "Public domain",
    },
]


CHANNELS_PER_TENSOR = 8


def stored_channels(count: int) -> list[int]:
    """Pick evenly spaced channels to publish, keeping the browser files small.

    Always includes the channel the 3D page draws, floor(0.37 * count).
    """
    if count <= CHANNELS_PER_TENSOR:
        return list(range(count))
    step = (count - 1) / (CHANNELS_PER_TENSOR - 1)
    channels = [round(i * step) for i in range(CHANNELS_PER_TENSOR)]
    shown = int(count * 0.37)
    nearest = min(range(1, CHANNELS_PER_TENSOR - 1), key=lambda i: abs(channels[i] - shown))
    channels[nearest] = shown
    return channels


def display_crop(image: Image.Image) -> Image.Image:
    return Compose([Resize(232), CenterCrop(224)])(image)


def quantize(array: np.ndarray) -> tuple[np.ndarray, float, float]:
    array = np.nan_to_num(array.astype(np.float32, copy=False))
    low, high = float(array.min()), float(array.max())
    if high == low:
        return np.zeros(array.shape, dtype=np.uint8), low, high
    encoded = np.rint((array - low) * (255.0 / (high - low))).clip(0, 255)
    return encoded.astype(np.uint8), low, high


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    weights = ResNet50_Weights.DEFAULT
    model = resnet50(weights=weights).eval()
    categories = weights.meta["categories"]
    preprocessing = weights.transforms()
    call_counts: defaultdict[str, int] = defaultdict(int)
    records: list[dict] = []
    payload = bytearray()

    def append_record(name: str, module: str, array: np.ndarray) -> None:
        encoded, low, high = quantize(array)
        channels = stored_channels(array.shape[0]) if array.ndim == 3 else None
        if channels is not None:
            encoded = encoded[channels]
        offset = len(payload)
        payload.extend(encoded.tobytes(order="C"))
        records.append(
            {
                "name": name,
                "module": module,
                "shape": list(array.shape),
                "offset": offset,
                "length": int(encoded.size),
                "min": low,
                "max": high,
                **({"channels": channels} if channels is not None else {}),
            }
        )

    interesting = (
        torch.nn.Conv2d,
        torch.nn.BatchNorm2d,
        torch.nn.ReLU,
        torch.nn.MaxPool2d,
        torch.nn.AdaptiveAvgPool2d,
        torch.nn.Linear,
        Bottleneck,
    )

    def capture(name: str):
        def hook(module, _inputs, output):
            if not isinstance(output, torch.Tensor):
                return
            call_counts[name] += 1
            suffix = f"#{call_counts[name]}" if call_counts[name] > 1 else ""
            key = f"{name}{suffix}"
            array = output.detach().cpu().float().squeeze(0).numpy()
            append_record(key, module.__class__.__name__, array)

        return hook

    handles = []
    for name, module in model.named_modules():
        if name and isinstance(module, interesting):
            handles.append(module.register_forward_hook(capture(name)))

    manifest = {
        "model": "torchvision ResNet-50 V1.5",
        "weights": "ResNet50_Weights.IMAGENET1K_V2",
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "input_shape": [3, 224, 224],
        "classes": len(categories),
        "encoding": "uint8 linear quantization per tensor; 'channels' lists the stored channels",
        "stem": {
            "kernel_shape": list(model.conv1.weight.shape),
            "kernel": model.conv1.weight.detach().cpu().flatten().tolist(),
            "stride": [2, 2],
            "padding": [3, 3],
            "batchnorm": {
                "weight": model.bn1.weight.detach().cpu().tolist(),
                "bias": model.bn1.bias.detach().cpu().tolist(),
                "running_mean": model.bn1.running_mean.detach().cpu().tolist(),
                "running_var": model.bn1.running_var.detach().cpu().tolist(),
                "eps": model.bn1.eps,
            },
        },
        "images": [],
    }

    for item in IMAGES:
        call_counts.clear()
        records.clear()
        payload.clear()
        image = Image.open(IMAGE_DIR / item["file"]).convert("RGB")
        crop = display_crop(image)
        crop_file = f"{item['id']}-224.jpg"
        crop.save(IMAGE_DIR / crop_file, quality=92, optimize=True)
        tensor = preprocessing(image).unsqueeze(0)
        append_record(
            "input.normalized",
            "InputTensor",
            tensor[0].detach().cpu().numpy(),
        )
        with torch.inference_mode():
            logits = model(tensor)[0]
            probabilities = logits.softmax(0)
        values, indices = probabilities.topk(5)
        binary_file = f"{item['id']}.bin"
        (OUTPUT_DIR / binary_file).write_bytes(payload)
        image_manifest = {
            **item,
            "original_size": list(image.size),
            "crop_file": f"assets/resnet50-images/{crop_file}",
            "binary": f"data/resnet50-activations/{binary_file}",
            "bytes": len(payload),
            "tensors": list(records),
            "logits": logits.tolist(),
            "probabilities": probabilities.tolist(),
            "top5": [
                {"class_id": int(index), "label": categories[index], "probability": float(value)}
                for value, index in zip(values, indices)
            ],
        }
        manifest["images"].append(image_manifest)
        print(item["id"], image_manifest["top5"][0], len(payload), "bytes")

    for handle in handles:
        handle.remove()
    (OUTPUT_DIR / "manifest.json").write_text(
        json.dumps(manifest, separators=(",", ":")), encoding="utf-8"
    )
    print("wrote", OUTPUT_DIR / "manifest.json")


if __name__ == "__main__":
    main()
