"""DDP training verification script.

Run with torchrun (Lightning detects the environment automatically):

    torchrun --nproc_per_node=4 main.py

Or on SLURM with srun (Lightning uses SLURM env vars):

    srun --ntasks=4 --gpus-per-task=1 python main.py

Three properties are verified on every run:

  1. Data coverage    — DistributedSampler gives every sample to exactly one rank.
  2. SyncBN stats     — BatchNorm running statistics are computed over the global
                        batch (all ranks), not each rank's local shard.
  3. Loss equivalence — mean of per-rank CE losses == CE on the full concatenated batch.

Toggle sync_batchnorm=False in the Trainer to intentionally break check #2 and
observe the failure message.
"""

from __future__ import annotations

import os
import re
import subprocess

#os.environ["NCCL_P2P_DISABLE"] = "1"  # P2P/CUMEM is broken on this node

import torch
from lightning import Trainer
from lightning.pytorch.strategies import DDPStrategy
from torch.utils.data import DataLoader

from callbacks import DataCoverageCallback, LossVerificationCallback, SyncBNVerificationCallback
from dataset import IndexedDataset
from model import SimpleModel
from module import DDPTestModule

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

N_SAMPLES = 120      # divisible by NUM_GPUS=4 → 30 samples per rank
N_FEATURES = 32
N_CLASSES = 10
HIDDEN = 64
BATCH_SIZE = 10      # per GPU → 40 globally; 3 batches per rank per epoch
N_EPOCHS = 2
LR = 1e-2
def _get_num_gpus() -> int:
    if world_size := os.environ.get("WORLD_SIZE"):
        return int(world_size)
    if ntasks := os.environ.get("SLURM_NTASKS"):
        return int(ntasks)
    if job_id := os.environ.get("SLURM_JOB_ID"):
        try:
            out = subprocess.check_output(["scontrol", "show", "job", job_id], text=True)
            if m := re.search(r"gres/gpu=(\d+)", out):
                return int(m.group(1))
        except Exception:
            pass
    return torch.cuda.device_count()

NUM_GPUS = _get_num_gpus()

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
        devices=NUM_GPUS,
        strategy=DDPStrategy(find_unused_parameters=False),
        sync_batchnorm=True,   # flip to False to see SyncBN check fail intentionally
        callbacks=[
            DataCoverageCallback(),
            SyncBNVerificationCallback(),
            LossVerificationCallback(),
        ],
        enable_progress_bar=True,
        logger=False,
        enable_checkpointing=False,
    )

    trainer.fit(module, train_dataloaders=loader)

    if trainer.is_global_zero:
        print("\nAll DDP verification checks passed.")


if __name__ == "__main__":
    main()
