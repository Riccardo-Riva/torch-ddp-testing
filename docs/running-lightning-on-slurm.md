# Running PyTorch Lightning DDP on this SLURM cluster

A field guide assembled while getting `main.py` to run correctly on multiple
GPUs. It covers (1) the environment quirks of this specific cluster/node,
(2) how SLURM actually manages jobs, steps, and GPUs, (3) how the launcher and
Lightning divide responsibilities, and (4) a checklist of things to keep in
mind. Commands assume the VS Code interactive allocation created by
`launch_vs_gpu.sh`.

---

## 0. TL;DR — how to run a script

Use the wrapper, which does the right thing automatically:

```bash
scripts/gpurun.sh main.py                      # DDP: one rank per allocated GPU
scripts/gpurun.sh scripts/train.py --epochs 5  # args pass through
NTASKS=1 scripts/gpurun.sh scripts/eval.py     # non-DDP single process
```

The equivalent raw command it runs:

```bash
srun --overlap --ntasks-per-node=<n_gpus> uv run --no-sync python <script.py>
```

**Rule of thumb:**
- **CPU-only work / notebooks** → run directly (`uv run python ...`); no `srun`.
- **Anything touching a GPU** → must go through `srun --overlap`, or it lands
  on other users' GPUs.

---

## 1. Environment quirks of this cluster

These are specific to this machine and bit us in order:

### 1.1 GPU driver caps CUDA at 12.8 → torch must be a cu128 build
- Node: 8× NVIDIA A40, driver **570.148.08**, which supports CUDA up to **12.8**
  (reports driver version `12080`).
- The default PyPI torch (`2.12.0+cu130`, built for CUDA 13.0) fails at init:
  *"NVIDIA driver too old"* — CUDA 13.0 needs driver 580+.
- Fix in `pyproject.toml`: pin `torch==2.11.0` from an explicit cu128 index
  (`https://download.pytorch.org/whl/cu128`). 2.11.0 is the newest cu128 wheel.

### 1.2 The NFS home has an exhausted quota → keep caches on /storage3
- `/home/rriva` is NFS with a per-user quota that is full; installing large CUDA
  wheels fails with **`Disk quota exceeded (os error 122)`**.
- `/storage3` has tens of TB free.
- Set `UV_CACHE_DIR` to a path on `/storage3` (e.g. `<project>/.uv-cache`, which
  `gpurun.sh` does by default). Make it permanent via `~/.bashrc` or
  `~/.config/uv/uv.toml` if you want it everywhere.

### 1.3 NCCL P2P is broken on this node → `NCCL_P2P_DISABLE=1`
- Multi-GPU NCCL hangs/crashes here unless P2P (peer-to-peer GPU transport) is
  disabled, because PCIe P2P / the cuMem path is broken on this node.
- Set `NCCL_P2P_DISABLE=1` **before** NCCL initializes (top of the script, or
  exported — `gpurun.sh` sets it by default).
- Cost: gradient all-reduce is staged through host memory (slower), but
  negligible for small models. For big models on a healthy node you'd want P2P.
- Worth trying `NCCL_CUMEM_ENABLE=0` alone first (keeps P2P bandwidth if only
  cuMem was the problem); use `NCCL_DEBUG=INFO` to see which transport NCCL picks.

---

## 2. How SLURM manages jobs, steps, and GPUs here

### 2.1 The three-level hierarchy
1. **Cluster** — all nodes.
2. **Job (allocation)** — what `salloc`/`sbatch` reserved (here: 24 CPUs, 64 GB,
   **2 GPUs** on node81). Yours for the job's lifetime; no other user gets them.
3. **Job steps** — created by `srun` *inside* the job. `srun` does **not** create
   a job; it creates a *step within* your existing job.

### 2.2 The VS Code session is itself a step holding everything
`launch_vs_gpu.sh` runs:
```bash
srun --gres=gpu:2 ... --job-name=vscode-node bash -c 'while true; do sleep 3600; done' &
```
So the job's primary step (`<jobid>.0`, "vscode-node") is just a **sleep loop**
that holds the entire allocation (`cpu=24, gres/gpu=2, mem=64G`). Your terminal
and the VS Code server are **not** children of that step — they are *adopted*
into the special `<jobid>.extern` step.

Consequences (verified):
- Your shell has **`SLURM_STEP_ID` unset** → you are not inside an `srun` step.
- Your shell has **`CUDA_VISIBLE_DEVICES` empty** → the GPU binding went to the
  sleeping step, not to you. `torch.cuda.device_count()` returns **8**, not 2.
- The `.extern` step confines you for **CPU/RAM** (cgroup) but **not GPUs**.

### 2.3 Why `srun` needs `--overlap`
- Since SLURM **20.11**, steps are **exclusive** by default — a new step wants a
  disjoint slice of resources. (This cluster runs 24.11.5.)
- Step `.0` already holds *all* CPUs/GPUs/memory, so a plain `srun` finds nothing
  free and prints **"step creation temporarily disabled, retrying (Requested
  nodes are busy)"** — then retries forever. "Busy" means *your own* sleep step,
  not other users.
- `--overlap` lets the new step **share** resources already assigned to other
  steps of the same job. It only ever shares within *your* job — never reaches
  another user. The new step still gets the correct GPU binding
  (`CUDA_VISIBLE_DEVICES=4,6`).

### 2.4 GPU isolation here is SOFT (cooperative, not enforced)
Checked `/etc/slurm/cgroup.conf`:
```
ConstrainCores=yes      # CPU hard-fenced
ConstrainRAMSpace=yes   # RAM hard-fenced
ConstrainSwapSpace=yes
# ConstrainDevices  ->  NOT set (defaults to "no")  ← GPUs NOT hard-fenced
```
- `/dev/nvidia0..7` are mode `0666` (world read/write); GPUs run in **Default**
  compute mode (multiple processes/users can share a GPU).
- So a SLURM "GPU allocation" here = **(a)** scheduler bookkeeping that never
  *assigns* the same GPU to two jobs, plus **(b)** an environment variable
  (`CUDA_VISIBLE_DEVICES`) set inside properly-bound steps. It is **not** a
  kernel-level fence.
- Therefore a GPU process started **outside** a bound step (your bare shell, a
  notebook, `uv run python` directly) sees all 8 GPUs and can silently run on
  GPUs that belong to other users. It "works" only by luck (Default compute
  mode + spare memory + tiny/short job); with a big model or a full GPU it would
  OOM you or a neighbor. Your process is also visible in others' `nvidia-smi`.

> If admins ever add `ConstrainDevices=yes`, bare GPU runs would *fail* instead
> of silently borrowing GPUs — the correct, safe behavior.

### 2.5 Why notebooks never hit "step" errors
Notebooks/`uv run` never call `srun`, so they never create a step → nothing for
SLURM to refuse. The Jupyter kernel just runs in the existing `.extern` context.
This is also why they get **no GPU confinement**: same reason, opposite cost.

| How launched | New srun step? | "step busy" error? | GPU-confined? |
|---|---|---|---|
| Notebook / `uv run python` | No | Never | **No** (sees all 8) |
| `srun --overlap ...` | Yes | No (overlap fixes it) | **Yes** (your GPUs) |

---

## 3. `CUDA_VISIBLE_DEVICES` and verifying the real GPU

- **Bare run**: nobody sets it → empty → torch sees all 8; Lightning's
  `set_device(local_rank)` picks physical GPUs 0,1 (wrong — likely others').
- **Under `srun --overlap`**: SLURM sets it to your GPUs (e.g. `4,6`).
- `torch.cuda.current_device()` returns the index **within the visible set**
  (0,1), *not* the physical GPU. To get the true card:
  - map it: `CUDA_VISIBLE_DEVICES.split(",")[current_device()]`, or
  - use the env-independent **UUID**: `torch.cuda.get_device_properties(d).uuid`,
    cross-referenced with `nvidia-smi -L`.

Drop this in a `LightningModule` to log where each rank actually landed:
```python
def on_train_start(self):
    import os
    cur = torch.cuda.current_device()
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    physical = cvd.split(",")[cur] if cvd else str(cur)
    p = torch.cuda.get_device_properties(cur)
    print(f"[rank {self.global_rank}] cuda:{cur} -> physical GPU {physical} "
          f"({p.name}, uuid={p.uuid})", flush=True)
```
Seeing `physical GPU 0` when you weren't allocated GPU 0 is your red flag.

---

## 4. Launcher vs. framework — who does what

Two distinct jobs:

| Layer | Responsibility | Who |
|---|---|---|
| **Launcher** | *Create* N processes (one per GPU); set `RANK`/`LOCAL_RANK`/`WORLD_SIZE` | `srun`, `torchrun`, or Lightning's own subprocess launcher |
| **Framework** | *Given* those processes, build the NCCL group, sync gradients | Lightning (`DDPStrategy`) |

Key point: **how many processes and which GPUs is decided before Python starts**,
so it can't live "inside" your script — Lightning reads it from env vars. You're
configuring the *launcher*, not Lightning.

### 4.1 The SLURM-native launch (idiomatic for Lightning)
```bash
srun --overlap --ntasks-per-node=<n_gpus> python script.py
```
- `srun` is the launcher; Lightning's `SLURMEnvironment` auto-detects ranks via
  `SLURM_PROCID` / `SLURM_LOCALID`. No `torchrun` needed.
- **Must** use `--ntasks-per-node` — Lightning explicitly rejects `--ntasks`
  (*"use --ntasks-per-node instead"*).
- **Don't** use `--gpus-per-task=1`: it makes each task see only 1 GPU while the
  script computes `devices=2`, causing
  *"You requested gpu [0,1] but your machine only has [0]"*. Let every task see
  all your GPUs and Lightning binds each rank to its own.

### 4.2 The torchrun launch (universal; good for plain torch DDP)
```bash
srun --overlap --ntasks=1 python -m torch.distributed.run --nproc_per_node=<n_gpus> script.py
```
- One srun task; `torchrun` spawns the ranks and sets `RANK`/`LOCAL_RANK`/
  `WORLD_SIZE`/`MASTER_ADDR`/`MASTER_PORT`.
- `torchrun` == `python -m torch.distributed.run` (the former is just a console
  wrapper; replaced the deprecated `torch.distributed.launch`).
- Works for Lightning too. Prefer this for non-SLURM clusters or plain
  `torch.distributed` scripts that expect torchrun's env vars.

### 4.3 The trap: `devices` vs `WORLD_SIZE`
`main.py`'s `_get_num_gpus()` checks env in order: `WORLD_SIZE` → `SLURM_NTASKS`
→ `scontrol gres/gpu` → `device_count()`. This matters:
- `torchrun` sets `WORLD_SIZE` (checked first) → correct count.
- `srun --ntasks-per-node=N` sets `SLURM_NTASKS=N` → correct count.
- Bare `srun --ntasks=1 python main.py` (letting Lightning self-spawn) →
  `SLURM_NTASKS=1` → only 1 GPU used. Use one of the two launchers above.

---

## 5. Checklist / TODOs to keep in mind

- [ ] **Never run GPU code directly** (`uv run python gpu_script.py`, or GPU work
      in a notebook) from the VS Code shell — it's unconfined and will use other
      users' GPUs. Always go through `scripts/gpurun.sh` / `srun --overlap`.
- [ ] **CPU-only work doesn't need `srun`** — run it directly; it's confined for
      CPU/RAM and never triggers step errors.
- [ ] **`--overlap` is mandatory** for every `srun` here (the VS Code sleep step
      holds the allocation).
- [ ] **Use `--ntasks-per-node`**, never `--ntasks` or `--gpus-per-task=1`, with
      Lightning.
- [ ] **Keep caches on `/storage3`** (`UV_CACHE_DIR`) — the NFS home quota is full.
- [ ] **`torch` stays on a cu128 build** (`torch==2.11.0`) until the node driver
      is upgraded past 580; don't let it drift to cu130.
- [ ] **`NCCL_P2P_DISABLE=1`** for any multi-GPU run on this node.
- [ ] **Verify placement** by logging the per-rank physical GPU/UUID; if you see
      a GPU you weren't allocated, stop — you're off your allocation.
- [ ] **Check your allocation** when unsure:
      `scontrol show job $SLURM_JOB_ID | grep -i gres` (count) and
      `srun --overlap --ntasks=1 bash -c 'echo $CUDA_VISIBLE_DEVICES'` (which GPUs).
- [ ] **Imports**: modules live in `src/` and are importable by bare name
      (`from callbacks import ...`) via the editable install (src layout). Adding
      a new module under `src/` means adding it to `py-modules` in
      `pyproject.toml` and re-running `uv sync`.

---

## 6. Quick reference commands

```bash
# what did SLURM give me?
scontrol show job $SLURM_JOB_ID | grep -iE 'gres|nodelist|numnodes'

# which physical GPUs are mine? (creates a confined step)
srun --overlap --ntasks=1 bash -c 'echo $CUDA_VISIBLE_DEVICES'

# what steps exist in my job? (shows the vscode sleep step + extern)
squeue -s -j $SLURM_JOB_ID

# is GPU isolation hard or soft?
grep -i constrain /etc/slurm/cgroup.conf

# run my script the right way
scripts/gpurun.sh main.py
```
