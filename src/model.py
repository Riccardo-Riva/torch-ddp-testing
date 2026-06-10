import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleModel(nn.Module):
    """Minimal feedforward model with a BatchNorm1d layer.

    When used inside a Lightning Trainer with sync_batchnorm=True the BN layer
    is replaced by SyncBatchNorm, whose statistics are computed over the global
    batch (all ranks combined) instead of each rank's local shard.
    """

    def __init__(self, n_features: int, n_classes: int = 10, hidden: int = 64) -> None:
        super().__init__()
        self.fc1 = nn.Linear(n_features, hidden)
        self.bn = nn.BatchNorm1d(hidden)
        self.fc2 = nn.Linear(hidden, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn(self.fc1(x)))
        return self.fc2(x)
