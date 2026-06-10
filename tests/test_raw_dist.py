"""Raw torch.distributed test — no Lightning — to isolate the hang."""
import os
import torch
import torch.distributed as dist

rank = int(os.environ["RANK"])
local_rank = int(os.environ["LOCAL_RANK"])
world_size = int(os.environ["WORLD_SIZE"])

print(f"[{rank}] starting, local_rank={local_rank}, world_size={world_size}", flush=True)

torch.cuda.set_device(local_rank)
print(f"[{rank}] set device to cuda:{local_rank}", flush=True)

dist.init_process_group(backend="nccl", device_id=torch.device("cuda", local_rank))
print(f"[{rank}] init_process_group done", flush=True)

dist.barrier()
print(f"[{rank}] barrier passed", flush=True)

# simple all_reduce
t = torch.ones(1, device=f"cuda:{local_rank}") * rank
print(f"[{rank}] before all_reduce: {t.item()}", flush=True)
dist.all_reduce(t)
print(f"[{rank}] after all_reduce: {t.item()}", flush=True)

dist.barrier()
print(f"[{rank}] second barrier passed", flush=True)

dist.destroy_process_group()
print(f"[{rank}] done", flush=True)
