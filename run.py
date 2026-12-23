"""Neuron collectives only work for 2, 4, 8, 16 or a multiple of 32 ranks.

    torchrun --nproc_per_node=4  run.py   # works
    torchrun --nproc_per_node=12 run.py   # fails
    torchrun --nproc_per_node=1  run.py   # fails
"""
import os

import torch
import torch.distributed as dist
import torch_neuronx  # noqa: F401

dist.init_process_group("neuron")
rank, world = dist.get_rank(), dist.get_world_size()
dev = torch.device(f"neuron:{int(os.environ['LOCAL_RANK'])}")
x = torch.full((4,), rank + 1.0, device=dev)
dist.all_reduce(x)
z = torch.full((2,), rank + 1.0, device=dev, requires_grad=True)
gathered = torch.cat(torch.distributed.nn.functional.all_gather(z))
gathered.sum().backward()
dist.barrier()
if rank == 0:
    print(f"world size {world}: all_reduce {x.cpu()[0].item()} (expected {world * (world + 1) / 2}), all_gather with backward ok")
    print("RESULT: works")
dist.destroy_process_group()
