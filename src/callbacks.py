"""Verification callbacks for DDP correctness testing.

Three independent checks run automatically during training:

1. DataCoverageCallback
   After every epoch, gathers all per-rank sample indices and asserts:
   - union == full dataset (no missing samples)
   - no index appears more than once (no overlap between ranks)

2. SyncBNVerificationCallback
   After the first training batch, gathers the pre-BN activations from every
   rank, computes the expected global mean/variance, and asserts that the
   BatchNorm layer's running statistics match those global values.
   Pass sync_batchnorm=False to Trainer to see this check FAIL (local-only BN).

3. LossVerificationCallback
   After each batch, gathers logits and labels from every rank to rank 0,
   recomputes cross-entropy on the full global batch, and asserts it equals
   the mean of the per-rank losses — proving DDP gradient averaging is
   equivalent to training on the full batch.
"""

from __future__ import annotations

import torch
import torch.distributed as dist
from lightning import Callback, LightningModule, Trainer


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _all_gather_variable(local: torch.Tensor, world_size: int) -> torch.Tensor:
    """All-gather 1-D or 2-D tensors of possibly different sizes per rank.

    Pads every rank's tensor to the maximum size, gathers, then trims.
    Returns the concatenated result (on every rank).
    """
    device = local.device
    local_size = torch.tensor([local.shape[0]], dtype=torch.long, device=device)
    all_sizes = [torch.zeros(1, dtype=torch.long, device=device) for _ in range(world_size)]
    dist.all_gather(all_sizes, local_size)

    max_size = int(max(s.item() for s in all_sizes))
    if local.dim() == 1:
        padded = torch.zeros(max_size, dtype=local.dtype, device=device)
        padded[: local.shape[0]] = local
        all_padded = [torch.zeros(max_size, dtype=local.dtype, device=device) for _ in range(world_size)]
    else:
        padded = torch.zeros(max_size, local.shape[1], dtype=local.dtype, device=device)
        padded[: local.shape[0]] = local
        all_padded = [torch.zeros(max_size, local.shape[1], dtype=local.dtype, device=device) for _ in range(world_size)]

    dist.all_gather(all_padded, padded)
    parts = [p[: s.item()] for p, s in zip(all_padded, all_sizes)]
    return torch.cat(parts, dim=0)


# ---------------------------------------------------------------------------
# 1. Data coverage
# ---------------------------------------------------------------------------

class DataCoverageCallback(Callback):
    """Verify every dataset sample is processed exactly once per epoch."""

    def on_train_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        world_size = trainer.world_size
        device = pl_module.device

        local_idx = torch.tensor(pl_module.seen_indices, dtype=torch.long, device=device)
        all_idx = _all_gather_variable(local_idx, world_size)

        if trainer.is_global_zero:
            n_dataset = len(trainer.train_dataloader.dataset)

            per_rank_counts = []
            offset = 0
            # Recompute per-rank sizes for display
            local_size = torch.tensor([local_idx.shape[0]], dtype=torch.long, device=device)
            all_sizes = [torch.zeros(1, dtype=torch.long, device=device) for _ in range(world_size)]
            # We already gathered above; gather sizes again just for display
            # (all_gather was called inside _all_gather_variable)
            for r in range(world_size):
                per_rank_counts.append("?")  # sizes were internal to helper

            seen_set = set(all_idx.cpu().tolist())
            expected_set = set(range(n_dataset))

            missing = expected_set - seen_set
            duplicates = len(all_idx) - len(seen_set)

            print(f"\n{'='*60}")
            print(f"[DataCoverage] epoch {trainer.current_epoch}")
            print(f"  Dataset size      : {n_dataset}")
            print(f"  Total samples seen: {len(all_idx)}")
            print(f"  Missing indices   : {len(missing)}")
            print(f"  Duplicate indices : {duplicates}")

            assert not missing, f"FAIL — {len(missing)} missing indices: {sorted(missing)[:20]}"
            assert duplicates == 0, f"FAIL — {duplicates} duplicate indices"
            print("  PASS: all samples covered exactly once")

        pl_module.seen_indices.clear()


# ---------------------------------------------------------------------------
# 2. SyncBN statistics
# ---------------------------------------------------------------------------

class SyncBNVerificationCallback(Callback):
    """Verify BatchNorm running stats reflect the global batch, not per-rank shards."""

    def on_train_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: object,
        batch: object,
        batch_idx: int,
    ) -> None:
        if batch_idx != 0:
            return

        world_size = trainer.world_size
        device = pl_module.device
        bn_input = pl_module.bn_input

        if bn_input is None:
            return

        # Gather pre-BN activations from all ranks → shape [N_global, hidden]
        global_input = _all_gather_variable(bn_input, world_size)  # available on all ranks

        # Compute expected global statistics
        expected_mean = global_input.mean(dim=0)
        expected_var = global_input.var(dim=0, unbiased=False)  # BN uses biased variance

        # After the first batch with default momentum=0.1:
        #   running_mean = (1 - m) * 0  + m * batch_mean  =  m * batch_mean
        #   running_var  = (1 - m) * 1  + m * batch_var
        bn = pl_module.model.bn
        m = bn.momentum  # 0.1 by default
        exp_running_mean = m * expected_mean
        exp_running_var = (1 - m) * torch.ones_like(expected_var) + m * expected_var

        if trainer.is_global_zero:
            actual_mean = bn.running_mean.cpu()
            actual_var = bn.running_var.cpu()
            exp_running_mean_cpu = exp_running_mean.cpu()
            exp_running_var_cpu = exp_running_var.cpu()

            print(f"\n{'='*60}")
            print(f"[SyncBN] batch 0, global batch size = {global_input.shape[0]}")
            print(f"  Expected running_mean[:3]: {exp_running_mean_cpu[:3].tolist()}")
            print(f"  Actual   running_mean[:3]: {actual_mean[:3].tolist()}")
            print(f"  Expected running_var[:3] : {exp_running_var_cpu[:3].tolist()}")
            print(f"  Actual   running_var[:3] : {actual_var[:3].tolist()}")

            try:
                torch.testing.assert_close(actual_mean, exp_running_mean_cpu, atol=1e-4, rtol=1e-4)
                torch.testing.assert_close(actual_var, exp_running_var_cpu, atol=1e-4, rtol=1e-4)
                print("  PASS: BN running stats match global batch statistics")
            except AssertionError as e:
                print(f"  FAIL: {e}")
                print("  (Expected if sync_batchnorm=False — BN sees only local shard)")
                raise


# ---------------------------------------------------------------------------
# 3. Loss equivalence
# ---------------------------------------------------------------------------

class LossVerificationCallback(Callback):
    """Verify the mean of per-rank CE losses equals CE computed on the full batch.

    For equal-sized shards and reduction='mean':
        full_batch_CE == mean(CE_rank0, CE_rank1, ..., CE_rankN)

    This holds because DDP averages gradients across ranks, which is
    mathematically equivalent to computing the loss on the concatenated batch.
    """

    def on_train_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: object,
        batch: object,
        batch_idx: int,
    ) -> None:
        world_size = trainer.world_size
        device = pl_module.device

        local_logits = pl_module.local_logits
        local_labels = pl_module.local_labels
        local_loss = pl_module.local_loss

        if local_logits is None:
            return

        # Gather all logits and labels
        global_logits = _all_gather_variable(local_logits, world_size)
        global_labels = _all_gather_variable(local_labels.unsqueeze(1), world_size).squeeze(1)

        # Gather per-rank scalar losses for the mean
        all_losses = [torch.zeros(1, device=device) for _ in range(world_size)]
        dist.all_gather(all_losses, local_loss.unsqueeze(0))

        if trainer.is_global_zero:
            import torch.nn.functional as F

            full_batch_loss = F.cross_entropy(global_logits, global_labels)
            mean_rank_losses = torch.stack([l.squeeze() for l in all_losses]).mean()

            print(f"\n{'='*60}")
            print(f"[LossCheck] batch {batch_idx}")
            print(f"  Full-batch CE loss      : {full_batch_loss.item():.6f}")
            print(f"  Mean of per-rank losses : {mean_rank_losses.item():.6f}")

            try:
                torch.testing.assert_close(
                    full_batch_loss, mean_rank_losses, atol=1e-5, rtol=1e-5
                )
                print("  PASS: DDP loss == full-batch loss")
            except AssertionError as e:
                print(f"  FAIL: {e}")
                raise
