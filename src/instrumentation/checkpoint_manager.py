"""Selected-checkpoint persistence without all-epoch activation dumps."""

from pathlib import Path

import torch


class CheckpointManager:
    def __init__(self, directory, epochs=(0, 1, 5, 10, 20, 30), enabled=True):
        self.directory = Path(directory)
        self.epochs = frozenset(int(epoch) for epoch in epochs)
        self.enabled = enabled

    def save(self, epoch, model, *, config, seed, split_fingerprint):
        if not self.enabled or epoch not in self.epochs:
            return None

        self.directory.mkdir(parents=True, exist_ok=True)
        destination = self.directory / f"epoch_{epoch:02d}.pt"
        temporary = destination.with_suffix(".pt.tmp")
        torch.save(
            {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "config": config,
                "seed": seed,
                "split_fingerprint": split_fingerprint,
            },
            temporary,
        )
        temporary.replace(destination)
        return destination
