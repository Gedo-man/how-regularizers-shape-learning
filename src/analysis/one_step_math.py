"""Exact softmax-cross-entropy math and a finite-difference parameter check."""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F


def stable_softmax(logits):
    logits = np.asarray(logits, dtype=np.float64)
    shifted = logits - logits.max()
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum()


def cross_entropy_from_logits(logits, target):
    probabilities = stable_softmax(logits)
    return float(-np.log(probabilities[int(target)]))


def softmax_cross_entropy_gradient(logits, target):
    gradient = stable_softmax(logits)
    gradient[int(target)] -= 1.0
    return gradient


def finite_difference(loss_function, value, epsilon=1e-6):
    return (
        loss_function(value + epsilon) - loss_function(value - epsilon)
    ) / (2.0 * epsilon)


@dataclass(frozen=True)
class ParameterGradientCheck:
    parameter_name: str
    index: tuple
    analytical: float
    finite_difference: float
    absolute_error: float
    relative_error: float
    loss: float


def check_model_parameter_gradient(
    model,
    image,
    target,
    parameter_name="fc.weight",
    index=(0, 0),
    epsilon=1e-3,
):
    model.eval()
    parameters = dict(model.named_parameters())
    if parameter_name not in parameters:
        raise KeyError(f"model has no parameter {parameter_name!r}")
    parameter = parameters[parameter_name]
    target_tensor = torch.as_tensor([target], dtype=torch.long, device=image.device)

    model.zero_grad(set_to_none=True)
    logits = model(image)
    loss = F.cross_entropy(logits, target_tensor)
    loss.backward()
    analytical = float(parameter.grad[index].item())
    original = float(parameter.data[index].item())

    with torch.no_grad():
        parameter.data[index] = original + epsilon
        plus = float(F.cross_entropy(model(image), target_tensor).item())
        parameter.data[index] = original - epsilon
        minus = float(F.cross_entropy(model(image), target_tensor).item())
        parameter.data[index] = original

    numerical = (plus - minus) / (2.0 * epsilon)
    absolute_error = abs(analytical - numerical)
    scale = max(abs(analytical), abs(numerical), 1e-12)
    return ParameterGradientCheck(
        parameter_name=parameter_name,
        index=tuple(index),
        analytical=analytical,
        finite_difference=numerical,
        absolute_error=absolute_error,
        relative_error=absolute_error / scale,
        loss=float(loss.item()),
    )
