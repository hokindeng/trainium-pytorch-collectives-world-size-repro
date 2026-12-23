# Collectives: world size 1 fails in all_gather backward; NEURON_RT_VISIBLE_CORES=4-7,20-23 counted as two cores

**Area:** collectives · error handling · **Status:** reproduces on torch-neuronx 2.14.3.1 with neuronx-cc 2.29 (December 2026) · **Run time:** under a minute per run

Two small things in the `neuron` process-group backend.

**1. World size 1.** With 12 ranks, `init_process_group("neuron")` fails with `Unsupported topology. Supported number of Logical NeuronCores is 1, 2, 4, 8, 16 or a multiple of 32`, which is clear. With 1 rank under `torchrun`, start-up succeeds (1 is in that list), and then the backward of `torch.distributed.nn.functional.all_gather` raises `unsupported world size 1, supported sizes: 2, 4, 8, 16, or multiples of 32`. The two messages disagree about world size 1, and a single-process run of DDP-ready code, a common debugging step, fails inside the loss instead of at start-up.

**2. A core list made of two ranges.** `NEURON_RT_VISIBLE_CORES=4-7,20-23` with 8 ranks makes `init_process_group` raise `local_rank 2 exceeds available visible cores (2)`: the list is counted as two entries. The explicit form `4,5,6,7,20,21,22,23` works.

## Expected

World size 1 either works in `all_gather` (returning the local tensor) or is rejected at `init_process_group`; a comma-separated list of ranges is expanded to its cores.

## Why it matters

Running DDP-ready code in a single process is the usual first debugging step; here it fails inside the loss. A core list written as two ranges is miscounted without a clear message.

## Run

Needs a Trainium instance with the Neuron PyTorch packages (we used the DLAMI environment `aws_neuronx_venv_torch_neuronx_2_14_3_1`); uses 1 to 12 ranks under `torchrun`. No dataset and no library other than `torch` and `torch-neuronx`.

```bash
torchrun --nproc_per_node=4 run.py
torchrun --nproc_per_node=12 run.py
torchrun --nproc_per_node=1 run.py
NEURON_RT_VISIBLE_CORES=4-7,20-23 torchrun --nproc_per_node=8 run.py
NEURON_RT_VISIBLE_CORES=4,5,6,7,20,21,22,23 torchrun --nproc_per_node=8 run.py
```

A run that works ends with `RESULT: works`; the others end with the error shown below. To pick the cores: set `NEURON_RT_VISIBLE_CORES` as in the commands above.

Files: `run.py` (`init_process_group`, then a differentiable `all_gather`).

## Output on trn2

```
$ torchrun --nproc_per_node=4 run.py
world size 4: all_reduce 10.0 (expected 10.0), all_gather with backward ok
RESULT: works

$ torchrun --nproc_per_node=12 run.py
ERROR   NRT:nrt_load_collectives   Unsupported topology. Supported number of Logical NeuronCores is 1, 2, 4, 8, 16 or a multiple of 32.  For other configurations, such as multiples of 2, consider using inf2 instances

$ torchrun --nproc_per_node=1 run.py
[rank0]:     gathered.sum().backward()
[rank0]: RuntimeError: unsupported world size 1, supported sizes: 2, 4, 8, 16, or multiples of 32

$ NEURON_RT_VISIBLE_CORES=4-7,20-23 torchrun --nproc_per_node=8 run.py
RuntimeError: local_rank 2 exceeds available visible cores (2)
RuntimeError: local_rank 3 exceeds available visible cores (2)
RuntimeError: local_rank 4 exceeds available visible cores (2)

$ NEURON_RT_VISIBLE_CORES=4,5,6,7,20,21,22,23 torchrun --nproc_per_node=8 run.py
world size 8: all_reduce 36.0 (expected 36.0), all_gather with backward ok
RESULT: works
```

Same text as a file: [`results/trn2_output.txt`](results/trn2_output.txt).

## Environment

```
torch-neuronx             : 2.14.3.1.5+b3b0a82
torch                     : 2.14.0+cpu
neuronx-cc                : 2.29.40821.0+49bd17bc
nki                       : 0.8.1+48175565016.gc1567cff
Neuron driver             : 2.32.27.0
aws-neuronx-runtime-lib   : 2.36.47.0-16ab5d80c
aws-neuronx-collectives   : 2.36.15.0-8875d385c
aws-neuronx-tools         : 2.34.58.0-e55ceef94
instance type             : trn2.48xlarge
logical NeuronCore config : 2
device usable from torch  : yes
OS                        : Linux-7.0.0-1021-aws-x86_64-with-glibc2.39
Python                    : 3.12.3
```

(`python -m torch_neuronx.collect_env`, Neuron DLAMI venv `aws_neuronx_venv_torch_neuronx_2_14_3_1`.)

## Context

Found while adding Trainium support (native PyTorch backend) to [stable-pretraining](https://github.com/galilai-group/stable-pretraining), a self-supervised learning library, by comparing every method with CPU on identical weights, inputs and random draws. Reported to the AWS Neuron team as [aws-neuron/torch-neuronx#1079](https://github.com/aws-neuron/torch-neuronx/issues/1079).

Author: Hokin Deng · License: Apache-2.0
