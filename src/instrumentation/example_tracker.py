"""Per-example event logging using compact, ID-addressed arrays."""

from pathlib import Path

import numpy as np
import torch


def true_class_margin(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    true_logits = logits.gather(1, targets[:, None]).squeeze(1)
    alternatives = logits.clone()
    alternatives.scatter_(1, targets[:, None], -torch.inf)
    return true_logits - alternatives.max(dim=1).values


class ExampleTracker:
    """Track correctness, prediction, confidence, and margin each epoch."""

    def __init__(self, example_ids, targets, epochs):
        self.example_ids = np.asarray(example_ids, dtype=np.int64)
        self.targets = np.asarray(targets, dtype=np.int8)
        self.epochs = int(epochs)
        if len(self.example_ids) != len(self.targets):
            raise ValueError("example_ids and targets must have equal length")
        if len(np.unique(self.example_ids)) != len(self.example_ids):
            raise ValueError("example_ids must be unique")

        shape = (self.epochs, len(self.example_ids))
        self.correct = np.zeros(shape, dtype=np.bool_)
        self.prediction = np.zeros(shape, dtype=np.int8)
        self.confidence = np.zeros(shape, dtype=np.float16)
        self.margin = np.zeros(shape, dtype=np.float16)
        self._seen = np.zeros(shape, dtype=np.bool_)

        max_id = int(self.example_ids.max(initial=-1))
        self._id_to_position = np.full(max_id + 1, -1, dtype=np.int64)
        self._id_to_position[self.example_ids] = np.arange(len(self.example_ids))

    def record(self, epoch_index, ids, targets, logits):
        ids_array = np.asarray(ids.detach().cpu(), dtype=np.int64)
        target_array = np.asarray(targets.detach().cpu(), dtype=np.int64)
        if ids_array.max(initial=-1) >= len(self._id_to_position):
            raise ValueError("encountered an ID outside the tracked split")
        positions = self._id_to_position[ids_array]
        if np.any(positions < 0):
            raise ValueError("encountered an ID outside the tracked split")
        if np.any(self._seen[epoch_index, positions]):
            raise ValueError("an example was recorded more than once in one epoch")

        probabilities = torch.softmax(logits.detach(), dim=1)
        confidence, prediction = probabilities.max(dim=1)
        margins = true_class_margin(logits.detach(), targets)

        self.correct[epoch_index, positions] = (
            prediction.cpu().numpy() == target_array
        )
        self.prediction[epoch_index, positions] = prediction.cpu().numpy()
        self.confidence[epoch_index, positions] = confidence.cpu().numpy()
        self.margin[epoch_index, positions] = margins.cpu().numpy()
        self._seen[epoch_index, positions] = True

    def assert_epoch_complete(self, epoch_index):
        missing = int((~self._seen[epoch_index]).sum())
        if missing:
            raise RuntimeError(
                f"epoch {epoch_index + 1} is missing {missing} tracked examples"
            )

    def save(self, path, completed_epochs=None):
        completed = self.epochs if completed_epochs is None else int(completed_epochs)
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        with temporary.open("wb") as output:
            np.savez_compressed(
                output,
                example_ids=self.example_ids,
                targets=self.targets,
                epoch=np.arange(1, completed + 1, dtype=np.int16),
                correct=self.correct[:completed],
                prediction=self.prediction[:completed],
                confidence=self.confidence[:completed],
                margin=self.margin[:completed],
            )
        temporary.replace(destination)


def save_prediction_snapshot(path, ids, targets, logits):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("wb") as output:
        np.savez_compressed(
            output,
            example_ids=np.asarray(ids, dtype=np.int64),
            targets=np.asarray(targets, dtype=np.int8),
            logits=np.asarray(logits, dtype=np.float16),
        )
    temporary.replace(destination)
