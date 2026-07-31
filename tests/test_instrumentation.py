import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from instrumentation.example_tracker import ExampleTracker


def test_example_tracker_preserves_original_id_alignment(tmp_path):
    tracker = ExampleTracker(
        example_ids=np.array([2, 5, 9]),
        targets=np.array([0, 1, 1]),
        epochs=1,
    )
    tracker.record(
        0,
        ids=torch.tensor([9, 2]),
        targets=torch.tensor([1, 0]),
        logits=torch.tensor([[0.0, 2.0], [3.0, 1.0]]),
    )
    tracker.record(
        0,
        ids=torch.tensor([5]),
        targets=torch.tensor([1]),
        logits=torch.tensor([[2.0, 1.0]]),
    )
    tracker.assert_epoch_complete(0)
    destination = tmp_path / "tracker.npz"
    tracker.save(destination, completed_epochs=1)

    with np.load(destination) as saved:
        assert np.array_equal(saved["example_ids"], [2, 5, 9])
        assert np.array_equal(saved["correct"][0], [True, False, True])
        assert saved["margin"][0, 1] < 0
