"""Compact instrumentation for the learning-dynamics study."""

from .checkpoint_manager import CheckpointManager
from .example_tracker import ExampleTracker, save_prediction_snapshot
from .metrics import gradient_l2_norm, parameter_l2_norm

__all__ = [
    "CheckpointManager",
    "ExampleTracker",
    "gradient_l2_norm",
    "parameter_l2_norm",
    "save_prediction_snapshot",
]
