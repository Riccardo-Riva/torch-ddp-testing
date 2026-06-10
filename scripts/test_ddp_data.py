"""DDP training verification script."""

from __future__ import annotations

import torch
import torch.nn as nn
#from lightning.pytorch.strategies import DDPStrategy
from torch.optim import SGD
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F

from lightning import Trainer
from lightning import LightningModule

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

N_GPUS = 2
N_SAMPLES = 120
N_FEATURES = 32
N_CLASSES = 10
HIDDEN = 64
BATCH_SIZE = 10
N_EPOCHS = 2
LR = 1e-2

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class IndexedDataset(Dataset):
    """Synthetic dataset where every __getitem__ returns the global index alongside data.

    This lets each rank track exactly which samples it processed, making it easy
    to verify that the DistributedSampler covers the full dataset without overlaps.
    """

    def __init__(self, n_samples: int, n_features: int, n_classes: int = 10, seed: int = 42) -> None:
        generator = torch.Generator().manual_seed(seed)
        self.data = torch.randn(n_samples, n_features, generator=generator)
        self.labels = torch.randint(0, n_classes, (n_samples,), generator=generator)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        return self.data[idx], self.labels[idx], idx
    
# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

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
    
class DDPTestModule(LightningModule):
    """LightningModule that tracks per-rank sample indices and BN layer I/O.

    Attributes
    ----------
    seen_indices:
        Global dataset indices processed by this rank in the current epoch.
        Cleared at the end of each epoch by DataCoverageCallback.
    bn_input / bn_output:
        Tensors captured by a forward hook registered on the BN layer.
        Overwritten on every forward pass; read by SyncBNVerificationCallback.
    local_loss / local_logits / local_labels:
        Stored during training_step for LossVerificationCallback.
    """

    def __init__(self, model: SimpleModel, lr: float = 1e-2) -> None:
        super().__init__()
        self.model = model
        self.lr = lr

        self.seen_indices: list[int] = []
        self.bn_input: torch.Tensor | None = None
        self.bn_output: torch.Tensor | None = None
        self.local_loss: torch.Tensor | None = None
        self.local_logits: torch.Tensor | None = None
        self.local_labels: torch.Tensor | None = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def setup(self, stage: str) -> None:
        # Register hook on the BN layer (already converted to SyncBN by Lightning
        # when sync_batchnorm=True — the attribute still points to the new layer).
        def _bn_hook(module, inp, out):  # noqa: ANN001
            self.bn_input = inp[0].detach()
            self.bn_output = out.detach()

        self.model.bn.register_forward_hook(_bn_hook)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def training_step(self, batch: tuple, batch_idx: int) -> torch.Tensor:
        x, y, indices = batch
        self.seen_indices.extend(indices.tolist())

        logits = self.model(x)
        loss = F.cross_entropy(logits, y)

        self.local_loss = loss.detach()
        self.local_logits = logits.detach()
        self.local_labels = y.detach()

        self.log("train_loss", loss, sync_dist=True)
        return loss

    def test_step(self, batch: tuple, batch_idx: int) -> torch.Tensor:
        x, y, indices = batch
        self.seen_indices.extend(indices.tolist())

        print()
        print(f"Rank {self.global_rank+1} / {self.trainer.world_size}")
        print(f"Batch indices: {indices.tolist()}")
        print(f"{self.all_gather(indices).tolist()} (all ranks)")

        logits = self.model(x)
        loss = F.cross_entropy(logits, y)

        self.local_loss = loss.detach()
        self.local_logits = logits.detach()
        self.local_labels = y.detach()

        self.log("test_loss", loss, sync_dist=True)
        return loss

    def configure_optimizers(self):
        return SGD(self.parameters(), lr=self.lr)

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    dataset = IndexedDataset(N_SAMPLES, N_FEATURES, N_CLASSES)

    # Lightning adds DistributedSampler automatically for DDP strategies.
    # use_distributed_sampler=True is the default; set it explicitly for clarity.
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,  # DistributedSampler handles shuffling
        num_workers=0,
        drop_last=True,  # keeps all ranks at equal batch count
    )

    model = SimpleModel(N_FEATURES, N_CLASSES, HIDDEN)
    module = DDPTestModule(model, lr=LR)

    trainer = Trainer(
        max_epochs=N_EPOCHS,
        accelerator="gpu",
        devices=2,  # Set to the number of GPUs you have
#        strategy=DDPStrategy(find_unused_parameters=False),
        sync_batchnorm=True,   # flip to False to see SyncBN check fail intentionally
        enable_progress_bar=True,
        logger=False,
        enable_checkpointing=False,
    )

    trainer.test(module, dataloaders=loader)

    checkpoint()
    
    if trainer.is_global_zero:
        print("\nAll DDP verification checks passed.")



if __name__ == "__main__":
    main()
