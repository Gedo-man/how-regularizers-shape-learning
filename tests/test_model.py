"""
Sanity checks, not a full test suite -- just enough to catch shape bugs
and config-wiring mistakes before you spend GPU time on a broken run.

Usage (run from the project root):
    python tests/test_model.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch
from model import build_model


def test_forward_pass_shapes():
    for norm_type in ["batchnorm", "groupnorm", "none"]:
        config = {"num_classes": 10, "norm_type": norm_type, "dropout_p": 0.2}
        model = build_model(config)
        x = torch.randn(4, 3, 32, 32)
        out = model(x)
        assert out.shape == (4, 10), f"bad output shape for norm_type={norm_type}: {out.shape}"
    print("PASS: forward pass shape checks (batchnorm, groupnorm, none)")


def test_named_feature_shapes():
    model = build_model(
        {"num_classes": 10, "norm_type": "batchnorm", "dropout_p": 0.0}
    )
    model.eval()
    features = model.forward_features(torch.randn(2, 3, 32, 32))
    assert features["stem"].shape == (2, 64, 32, 32)
    assert features["layer1"].shape == (2, 64, 32, 32)
    assert features["layer2"].shape == (2, 128, 16, 16)
    assert features["layer3"].shape == (2, 256, 8, 8)
    assert features["pooled"].shape == (2, 256)


def test_param_count_reasonable():
    config = {"num_classes": 10, "norm_type": "batchnorm", "dropout_p": 0.0}
    model = build_model(config)
    n_params = sum(p.numel() for p in model.parameters())
    assert 100_000 < n_params < 20_000_000, f"suspicious param count: {n_params}"
    print(f"PASS: param count check ({n_params:,} params)")


def test_dropout_changes_output_in_train_mode():
    # crude but useful: with dropout_p > 0 and model.train(), repeated
    # forward passes on the same input should NOT be identical.
    config = {"num_classes": 10, "norm_type": "batchnorm", "dropout_p": 0.5}
    model = build_model(config)
    model.train()
    x = torch.randn(8, 3, 32, 32)
    out1 = model(x)
    out2 = model(x)
    assert not torch.allclose(out1, out2), "dropout_p=0.5 but outputs identical in train mode"
    print("PASS: dropout is actually active in train mode")


if __name__ == "__main__":
    test_forward_pass_shapes()
    test_named_feature_shapes()
    test_param_count_reasonable()
    test_dropout_changes_output_in_train_mode()
    print("\nall sanity checks passed")
