"""Minimal DDP test to isolate hang."""
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from lightning import LightningModule, Trainer
from torch.optim import SGD


class MinimalModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(32, 10)

    def forward(self, x):
        return self.fc(x)


class MinimalModule(LightningModule):
    def __init__(self):
        super().__init__()
        self.model = MinimalModel()

    def training_step(self, batch, batch_idx):
        x, y = batch
        loss = F.cross_entropy(self.model(x), y)
        print(f"  rank={self.global_rank} batch={batch_idx} loss={loss.item():.4f}", flush=True)
        return loss

    def configure_optimizers(self):
        return SGD(self.parameters(), lr=1e-2)


if __name__ == "__main__":
    print(f"RANK={os.environ.get('RANK')} LOCAL_RANK={os.environ.get('LOCAL_RANK')} WORLD_SIZE={os.environ.get('WORLD_SIZE')}", flush=True)

    data = TensorDataset(torch.randn(40, 32), torch.randint(0, 10, (40,)))
    loader = DataLoader(data, batch_size=10, num_workers=0)

    module = MinimalModule()

    trainer = Trainer(
        max_epochs=1,
        accelerator="gpu",
        devices=2,
        strategy="ddp",
        sync_batchnorm=False,
        callbacks=[],
        enable_progress_bar=False,
        logger=False,
        enable_checkpointing=False,
    )

    print("calling trainer.fit...", flush=True)
    trainer.fit(module, train_dataloaders=loader)
    print("done.", flush=True)
