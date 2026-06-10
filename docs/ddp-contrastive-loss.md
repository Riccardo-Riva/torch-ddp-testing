# DDP with Contrastive Loss — Notes

Reference notes on running DDP training in PyTorch Lightning, with a focus on
contrastive losses that require the **full global batch** gathered across ranks.

---

## 1. Inspecting DDP state

Useful commands when verifying how Lightning distributes data and processes.

### Rank / process identity

Inside a `LightningModule`:

```python
self.global_rank          # unique id across ALL processes (0..world_size-1)
self.local_rank           # id within the current NODE (0..gpus_per_node-1)
self.trainer.world_size   # total number of processes
self.trainer.node_rank
self.trainer.is_global_zero   # True only on global_rank == 0
```

Raw torch equivalents (once the process group is up):

```python
import torch.distributed as dist
dist.is_initialized()
dist.get_rank()           # == global_rank
dist.get_world_size()
dist.get_backend()        # 'nccl' for GPU DDP
```

Environment variables set by Lightning/torchrun:
`RANK`, `LOCAL_RANK`, `WORLD_SIZE`, `MASTER_ADDR`, `MASTER_PORT`.

### Which GPU this rank uses

```python
self.device                    # torch.device, e.g. cuda:1
torch.cuda.current_device()    # int index
torch.cuda.device_count()      # GPUs visible to this process
torch.cuda.get_device_name(self.device)
next(self.parameters()).device # where the weights actually live
```

### Local vs global batch

Each rank's `training_step` only sees its **local shard**:

```python
def training_step(self, batch, batch_idx):
    x, y, idx = batch
    local_bs = x.size(0)                              # per-rank batch size
    global_bs = local_bs * self.trainer.world_size   # effective batch
```

Gather data across ranks:

```python
gathered = self.all_gather(x)        # [world_size, local_bs, ...]  (Lightning helper)

# raw torch
gathered = [torch.zeros_like(x) for _ in range(self.trainer.world_size)]
dist.all_gather(gathered, x)
```

### Sampler / data distribution

```python
loader  = self.trainer.train_dataloader
sampler = loader.sampler              # DistributedSampler
sampler.num_replicas                  # == world_size
sampler.rank
sampler.total_size                    # padded length
len(sampler)                          # samples THIS rank gets
```

### Avoiding duplicate prints

Every rank runs `main()`, so guard output:

```python
from lightning.pytorch.utilities import rank_zero_info, rank_zero_only

rank_zero_info("printed once")

@rank_zero_only
def log_something(...): ...
```

Or `if self.trainer.is_global_zero: ...`.

---

## 2. Contrastive loss under DDP

### The problem

Contrastive losses (InfoNCE / NT-Xent / SimCLR, CLIP, supervised contrastive)
need negatives from the **whole batch**. Under DDP, each rank's `training_step`
only sees its local shard, so a locally-computed contrastive loss only contrasts
against local negatives — a different, weaker objective than single-GPU training
with the same global batch.

**Fix:** gather embeddings from all ranks and compute the loss over the full
global batch.

### The critical subtlety: gradients

Plain `torch.distributed.all_gather` **detaches** — gathered tensors from other
ranks have no `grad_fn`, so gradients never flow back. You need a
**differentiable all-gather**.

#### Option A — Lightning built-in (simplest)

```python
def training_step(self, batch, batch_idx):
    x, _, _ = batch
    z = self.model(x)                              # [local_bs, dim], has grad

    z_all = self.all_gather(z, sync_grads=True)    # [world_size, local_bs, dim]
    z_all = z_all.reshape(-1, z.size(-1))          # [global_bs, dim]

    loss = info_nce(z_all)                         # computed ONCE over global batch
    self.log("train_loss", loss, sync_dist=True)
    return loss
```

`sync_grads=True` makes the gather an autograd op so gradient reaches every
rank's contribution.

#### Option B — explicit `GatherLayer` (canonical SimCLR / open_clip pattern)

```python
class GatherLayer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        out = [torch.zeros_like(x) for _ in range(dist.get_world_size())]
        dist.all_gather(out, x)
        return tuple(out)

    @staticmethod
    def backward(ctx, *grads):
        all_grads = torch.stack(grads)
        dist.all_reduce(all_grads)         # sum gradients across ranks
        return all_grads[dist.get_rank()]  # return this rank's slice

def gather(z):
    return torch.cat(GatherLayer.apply(z), dim=0)
```

Both give identical, correct gradients. Prefer Option A unless you want no magic.

### Positive-pair indices after gathering

When gathered, rank `r`'s local samples live at offset `r * local_bs` in the
global tensor:

```python
rank   = self.global_rank
offset = rank * z.size(0)
# positive of local row i is global row (offset + i), matched to its pair
```

For CLIP-style (image/text), each rank computes the same full
`global_bs x global_bs` similarity matrix and labels are just
`arange(global_bs)` — no offset needed.

### Gotchas

- **Compute the loss once over the full gathered batch.** Every rank computes
  the same global loss; DDP averages gradients. With a differentiable gather
  this is mathematically correct.
- **`drop_last=True`** keeps `local_bs` equal across ranks so gather shapes line
  up. Required.
- **`find_unused_parameters=False`** is usually fine for contrastive — all
  params are used.
- **`sync_batchnorm=True`** matters: contrastive models are sensitive to BN
  statistics leaking across the batch.
- `sync_dist=True` on `self.log` only affects the *logged metric value*, not the
  gradient — the gather handles gradient sync.
