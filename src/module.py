from __future__ import annotations

import torch
import torch.nn.functional as F
from lightning import LightningModule
from torch.optim import SGD

from model import SimpleModel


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

    def configure_optimizers(self):
        return SGD(self.parameters(), lr=self.lr)
