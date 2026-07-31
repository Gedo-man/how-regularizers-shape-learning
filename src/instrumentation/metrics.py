"""Norm measurements used to connect optimization to generalization."""

import math

import torch


def parameter_l2_norm(model: torch.nn.Module) -> float:
    squared_norm = sum(
        parameter.detach().double().pow(2).sum().item()
        for parameter in model.parameters()
    )
    return math.sqrt(squared_norm)


def gradient_l2_norm(model: torch.nn.Module) -> float:
    squared_norm = sum(
        parameter.grad.detach().double().pow(2).sum().item()
        for parameter in model.parameters()
        if parameter.grad is not None
    )
    return math.sqrt(squared_norm)
