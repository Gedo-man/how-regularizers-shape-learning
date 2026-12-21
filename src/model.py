"""
Fixed ResNet-style architecture for the ablation study.

Architecture (depth, width, block count) is held CONSTANT across every
ablation condition — only regularization/normalization choices vary via
config. This is what makes the ablation clean: any accuracy difference
you measure is attributable to the factor you varied, not confounded
by an incidental architecture change. Do not "improve" the architecture
mid-study — if you want to study architecture, that's a different,
separate ablation with its own fixed regularization settings.
"""
import torch
import torch.nn as nn


def get_norm_layer(norm_type: str, num_channels: int, num_groups: int = 8):
    if norm_type == "batchnorm":
        return nn.BatchNorm2d(num_channels)
    elif norm_type == "groupnorm":
        return nn.GroupNorm(num_groups, num_channels)
    elif norm_type == "none":
        return nn.Identity()
    else:
        raise ValueError(f"Unknown norm_type: {norm_type!r}")


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, norm_type="batchnorm", dropout_p=0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.norm1 = get_norm_layer(norm_type, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.norm2 = get_norm_layer(norm_type, out_ch)
        self.dropout = nn.Dropout2d(dropout_p) if dropout_p > 0 else nn.Identity()
        self.relu = nn.ReLU(inplace=True)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride, bias=False),
                get_norm_layer(norm_type, out_ch),
            )

    def forward(self, x):
        out = self.relu(self.norm1(self.conv1(x)))
        out = self.dropout(out)
        out = self.norm2(self.conv2(out))
        out = out + self.shortcut(x)
        return self.relu(out)


class AblationResNet(nn.Module):
    """
    Small ResNet sized for 32x32 (CIFAR-scale) images.
    64 -> 128 -> 256 channels, one ResBlock per stage. 1,227,594
    parameters with BatchNorm (checked in tests/test_model.py).
    """
    def __init__(self, num_classes=10, norm_type="batchnorm", dropout_p=0.0):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 3, 1, 1, bias=False),
            get_norm_layer(norm_type, 64),
            nn.ReLU(inplace=True),
        )
        self.layer1 = ResBlock(64, 64, stride=1, norm_type=norm_type, dropout_p=dropout_p)
        self.layer2 = ResBlock(64, 128, stride=2, norm_type=norm_type, dropout_p=dropout_p)
        self.layer3 = ResBlock(128, 256, stride=2, norm_type=norm_type, dropout_p=dropout_p)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(256, num_classes)

    def forward_features(self, x):
        """Return named representations without changing the classifier path."""
        stem = self.stem(x)
        layer1 = self.layer1(stem)
        layer2 = self.layer2(layer1)
        layer3 = self.layer3(layer2)
        pooled = self.pool(layer3).flatten(1)
        return {
            "stem": stem,
            "layer1": layer1,
            "layer2": layer2,
            "layer3": layer3,
            "pooled": pooled,
        }

    def forward_with_features(self, x):
        features = self.forward_features(x)
        return self.fc(features["pooled"]), features

    def forward(self, x):
        return self.fc(self.forward_features(x)["pooled"])


def build_model(config: dict) -> nn.Module:
    return AblationResNet(
        num_classes=config.get("num_classes", 10),
        norm_type=config.get("norm_type", "batchnorm"),
        dropout_p=config.get("dropout_p", 0.0),
    )
