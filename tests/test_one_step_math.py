import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from analysis.one_step_math import (
    check_model_parameter_gradient,
    finite_difference,
    softmax_cross_entropy_gradient,
)


def test_logit_gradient_matches_finite_differences():
    logits = np.array([0.2, -0.3, 1.1])
    target = 1
    analytical = softmax_cross_entropy_gradient(logits, target)

    def loss(candidate):
        shifted = candidate - candidate.max()
        probabilities = np.exp(shifted) / np.exp(shifted).sum()
        return -np.log(probabilities[target])

    numerical = np.array(
        [
            finite_difference(
                lambda value, index=index: loss(
                    np.where(np.arange(len(logits)) == index, value, logits)
                ),
                logits[index],
            )
            for index in range(len(logits))
        ]
    )
    assert np.allclose(analytical, numerical, atol=1e-7)
    assert abs(analytical.sum()) < 1e-12


def test_model_parameter_gradient_matches_finite_difference():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Flatten(), nn.Linear(4, 3)).double()
    image = torch.tensor([[[[0.2, -0.5], [1.0, 0.3]]]], dtype=torch.float64)
    check = check_model_parameter_gradient(
        model,
        image,
        target=2,
        parameter_name="1.weight",
        index=(2, 1),
        epsilon=1e-6,
    )
    assert check.relative_error < 1e-7
