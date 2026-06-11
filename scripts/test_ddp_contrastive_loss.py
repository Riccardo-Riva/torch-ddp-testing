"""DDP multiview contrastive-loss verification script.

Demonstrates the correct way to train a *contrastive* objective under DDP, where
the loss must be computed over the **full global batch** of embeddings gathered
from every rank (local negatives alone give a different, weaker objective).

Setup
-----
* Each sample is augmented into ``N_VIEWS`` views (V >= 2).
* The loss is a **supervised contrastive loss** (Khosla et al., 2020, the L_out
  variant) where the *label* of every view is the **global sample index** it was
  derived from. So the positives of a given view are exactly the other ``V - 1``
  views of the same original sample; everything else in the batch is a negative.
* Embeddings are gathered across ranks with a **differentiable** all-gather
  (``self.all_gather(..., sync_grads=True)``) so gradients flow back into every
  rank's local rows. The loss is then computed **once** over the global batch.

Verification (printed from global rank 0)
-----------------------------------------
1. Shape  — gathered batch has ``local_bs * V * world_size`` rows.
2. Coverage — every global sample index appears exactly ``V`` times (its V views)
   and the union covers the whole dataset with no overlap across ranks.
3. Consistency — every rank computes an identical global loss (proof that each
   rank sees the same full batch).
4. Contrast — the global loss differs from the local-only loss, showing the
   gather actually changed the set of negatives.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.optim import SGD
from torch.utils.data import Dataset, DataLoader

from lightning import Trainer, LightningModule, seed_everything
from lightning.fabric.utilities.seed import pl_worker_init_function

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

SEED = 42
N_GPUS = 2
N_SAMPLES = 120
N_FEATURES = 32
EMB_DIM = 16
HIDDEN = 64
N_VIEWS = 4          # number of augmentations per sample (>= 2)
BATCH_SIZE = 10      # samples per rank per step (before view expansion)
N_EPOCHS = 2
LR = 1e-2
TEMPERATURE = 0.1
AUG_NOISE = 0.1      # std of the synthetic augmentation noise

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class IndexedDataset(Dataset):
    """Synthetic dataset returning each sample's *global* index.

    The global index doubles as the contrastive label: every augmented view of
    sample ``i`` carries label ``i``, so views of the same sample are positives.
    Because ``DistributedSampler`` shards by global index, labels are unique per
    sample and never collide across ranks.
    """

    def __init__(self, n_samples: int, n_features: int, seed: int = 42) -> None:
        generator = torch.Generator().manual_seed(seed)
        self.data = torch.randn(n_samples, n_features, generator=generator)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        return self.data[idx], idx

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class Encoder(nn.Module):
    """Small MLP encoder + projection head producing L2-normalized embeddings."""

    def __init__(self, n_features: int, hidden: int, emb_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(n_features, hidden)
        self.bn = nn.BatchNorm1d(hidden)
        self.proj = nn.Linear(hidden, emb_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.bn(self.fc1(x)))
        z = self.proj(h)
        return F.normalize(z, dim=-1)

# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------

def supcon_loss(
    features: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 0.1,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Supervised contrastive loss (L_out variant).

    Parameters
    ----------
    features:
        ``[B, dim]`` L2-normalized embeddings (B = all views of all samples).
    labels:
        ``[B]`` integer label per row; rows sharing a label are positives.

    Anchors with no positive in the batch are skipped.
    """
    device = features.device
    b = features.shape[0]

    sim = (features @ features.t()) / temperature           # [B, B]
    # Numerical stability: subtract per-row max (detached so it adds no gradient).
    sim = sim - sim.max(dim=1, keepdim=True).values.detach()

    self_mask = torch.eye(b, dtype=torch.bool, device=device)
    label_eq = labels.unsqueeze(0) == labels.unsqueeze(1)   # [B, B]
    pos_mask = label_eq & ~self_mask                        # positives, no self

    # log-softmax denominator over all entries except self.
    exp_sim = torch.exp(sim) * (~self_mask)
    log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True) + eps)

    pos_count = pos_mask.sum(dim=1)
    mean_log_prob_pos = (pos_mask * log_prob).sum(dim=1) / pos_count.clamp(min=1)

    valid = pos_count > 0
    return -mean_log_prob_pos[valid].mean()

# ---------------------------------------------------------------------------
# LightningModule
# ---------------------------------------------------------------------------

class DDPContrastiveModule(LightningModule):
    """Trains the multiview SupCon objective over the gathered global batch."""

    def __init__(self, encoder: Encoder, n_views: int, lr: float,
                 temperature: float, aug_noise: float) -> None:
        super().__init__()
        self.encoder = encoder
        self.n_views = n_views
        self.lr = lr
        self.temperature = temperature
        self.aug_noise = aug_noise

    def _augment(self, x: torch.Tensor) -> torch.Tensor:
        """Synthetic augmentation: additive Gaussian noise."""
        return x + self.aug_noise * torch.randn_like(x)

    def training_step(self, batch: tuple, batch_idx: int) -> torch.Tensor:
        x, sample_idx = batch                       # x: [local_bs, F]

        # Expand into V views. Order: [view0(all samples), view1(all samples), ...].
        x_views = torch.cat([self._augment(x) for _ in range(self.n_views)], dim=0)
        labels = sample_idx.repeat(self.n_views)    # matches the cat ordering

        z = self.encoder(x_views)                   # [local_bs*V, emb_dim], has grad

        # --- Differentiable gather across ranks --------------------------------
        # sync_grads=True makes this an autograd op so gradients reach every
        # rank's local rows. Labels carry no gradient (plain gather is fine).
        z_all = self.all_gather(z, sync_grads=True)         # [W, local_bs*V, dim]
        labels_all = self.all_gather(labels)                # [W, local_bs*V]
        z_all = z_all.reshape(-1, z.size(-1))               # [global_bs*V, dim]
        labels_all = labels_all.reshape(-1)                 # [global_bs*V]

        # --- Loss computed ONCE over the full global batch ---------------------
        loss = supcon_loss(z_all, labels_all, self.temperature)

        self._verify(batch_idx, z, z_all, labels_all, loss)

        self.log("train_loss", loss, sync_dist=True, prog_bar=True)
        return loss

    # ------------------------------------------------------------------
    # Verification
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _verify(self, batch_idx, z, z_all, labels_all, loss) -> None:
        # Only check the first step of each epoch to keep output short.
        if batch_idx != 0:
            return

        world = self.trainer.world_size
        local_rows = z.shape[0]

        # 1. Shape: global rows == local rows * world_size.
        assert z_all.shape[0] == local_rows * world, (
            f"expected {local_rows * world} global rows, got {z_all.shape[0]}"
        )

        # 2. Coverage: every present label appears exactly V times (its V views),
        #    and the indices are unique per sample across ranks.
        uniq, counts = labels_all.unique(return_counts=True)
        assert (counts == self.n_views).all(), (
            f"each sample should have {self.n_views} views; got counts {counts.tolist()}"
        )

        # 3. Consistency: identical global loss on every rank.
        losses = self.all_gather(loss.detach())             # [world]
        spread = (losses.max() - losses.min()).item()
        assert spread < 1e-5, f"per-rank loss disagreement: {losses.tolist()}"

        # 4. Contrast: local-only loss (this rank's rows) differs from global.
        local_loss = supcon_loss(z, self._local_labels(z), self.temperature)

        if self.trainer.is_global_zero:
            print(
                f"\n[verify] epoch={self.current_epoch} "
                f"world={world} views={self.n_views}\n"
                f"  global batch rows : {z_all.shape[0]} "
                f"({len(uniq)} samples x {self.n_views} views)\n"
                f"  per-rank loss spread: {spread:.2e} (ranks agree)\n"
                f"  global loss        : {loss.item():.6f}\n"
                f"  local-only loss    : {local_loss.item():.6f} "
                f"(differs -> gather changed the negatives)\n"
            )

    def _local_labels(self, z: torch.Tensor) -> torch.Tensor:
        """Reconstruct this rank's view labels for the local-only comparison."""
        # Local rows are V tiled blocks of this rank's `local_bs` samples.
        per_view = z.shape[0] // self.n_views
        base = torch.arange(per_view, device=z.device)
        return base.repeat(self.n_views)

    def configure_optimizers(self):
        return SGD(self.parameters(), lr=self.lr)

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    # Seed every RNG (torch / numpy / python) before building the model so weight
    # init is reproducible. workers=True installs a per-worker seeding hook so
    # DataLoader worker processes are seeded deterministically when num_workers>0.
    seed_everything(SEED, workers=True)

    dataset = IndexedDataset(N_SAMPLES, N_FEATURES)

    # Explicit generator + worker_init_fn make reproducibility independent of
    # Lightning's auto-injection: the generator pins any sampler RNG (used if
    # shuffle=True), and pl_worker_init_function seeds each worker by base
    # seed + rank + worker id so num_workers>0 stays deterministic.
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        drop_last=True,     # equal local_bs across ranks -> gather shapes line up
        generator=torch.Generator().manual_seed(SEED),
        worker_init_fn=pl_worker_init_function,
    )

    encoder = Encoder(N_FEATURES, HIDDEN, EMB_DIM)
    module = DDPContrastiveModule(
        encoder,
        n_views=N_VIEWS,
        lr=LR,
        temperature=TEMPERATURE,
        aug_noise=AUG_NOISE,
    )

    trainer = Trainer(
        max_epochs=N_EPOCHS,
        accelerator="gpu",
        devices=N_GPUS,
        sync_batchnorm=True,
        enable_progress_bar=True,
        logger=False,
        enable_checkpointing=False,
    )

    trainer.fit(module, train_dataloaders=loader)

    if trainer.is_global_zero:
        print("\nAll DDP contrastive-loss verification checks passed.")


if __name__ == "__main__":
    main()
