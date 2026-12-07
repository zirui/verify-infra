# Does the requested layout fit one world of ranks?

`layout.py` checks a necessary condition **before** launching a recipe. A model
name or its number of active MoE parameters does not answer this question.
The [pinned inventory](layout-mi355x.jsonl) covers every MI355X YAML
under Primus's Megatron and TorchTitan example directories, including precision
variants and post-training. Of 141 files, 129 are LLM trainer recipes, 11 are
Megatron diffusion recipes and one is a TE precision rule. They are not
140 independent GPU runs.

| Default at world size 8 | Megatron | TorchTitan |
|---|---:|---:|
| Admits integer group and batch sizes | 91 | 25 |
| Incompatible without overriding the recipe | 24 | 0 |

Dense training needs `world = TP × PP × CP × DP`; expert parallelism uses
the **same** ranks. Megatron's expert grid needs `PP × EP × ETP` to divide
`world`. TorchTitan splits the data batch degree into replicate and shard,
and its sparse mesh also reserves the replicate dimension. The fixed global
batch must be a positive whole number of `local_batch × DP` microbatches.
The check models fixed batch sizes (no ramp-up or automatic batch decrease).
It doesn't check HBM capacity, activation sizes, expert/kernel support,
dataset availability, gradient correctness, or rendezvous.

For example, the resolved [DeepSeek V2 Lite](https://github.com/AMD-AGI/Primus/blob/462ae1552236ae7329d449e70c418ed8659e4a56/examples/megatron/configs/MI355X/deepseek_v2_lite-BF16-pretrain.yaml)
uses TP=PP=1 and EP=8: its dense data degree is **8**, not 1. The default
[V4 Flash](https://github.com/AMD-AGI/Primus/blob/462ae1552236ae7329d449e70c418ed8659e4a56/examples/megatron/configs/MI355X/deepseek_v4_flash-BF16-pretrain.yaml)
requests PP=8 and EP=8. That expert grid needs a multiple of 64 ranks.
Primus's [single-node Flash proxy](https://github.com/AMD-AGI/Primus/blob/462ae1552236ae7329d449e70c418ed8659e4a56/examples/deepseek-v4/run_deepseek_v4_flash_proxy.sh)
uses PP=1 and eight layers instead of 43. The proxy has a different scope.

## Reproduce

Use Python with PyYAML and a clean, trusted Primus checkout at
`462ae1552236ae7329d449e70c418ed8659e4a56`. The checker calls the real Primus
preset resolver (including inheritance, CLI-independent YAML overrides and
environment interpolation); it does not reimplement the YAML parser. Start
with no environment overrides to reproduce the checked-in defaults:

```bash
env -i HOME="$HOME" PATH="$PATH" python3 single_node/layout.py --primus /path/to/Primus
python3 -m unittest discover -s single_node
```

Specify repo-relative recipe paths to check a subset, `--world` to change the
rank budget, and Primus's own environment variables to test a proposed layout.
Each JSON line records the effective axes, source SHA and either a witness
layout or the failed constraint. `unresolved` means the input could not be
bound. The full inventory exits 1 because it contains incompatible recipes.

`check_witnesses.py` independently reconstructs the admitted layouts in the
backend implementations. Use each pinned backend checkout as `PYTHONPATH`
in an environment with its own dependencies:

```bash
PYTHONPATH=/path/to/Megatron-LM python3 single_node/check_witnesses.py megatron single_node/layout-mi355x.jsonl
PYTHONPATH=/path/to/torchtitan python3 single_node/check_witnesses.py torchtitan single_node/layout-mi355x.jsonl
```

All 91 Megatron witnesses covered every rank exactly once in each axis, matched
the dense/expert pipeline groups, and matched the actual fixed-batch calculator
(PyTorch 2.4.0, CPU). All 25 TorchTitan witnesses passed `ParallelDims.build_mesh`
and matched the predicted batch and expert-shard sizes (PyTorch
2.17.0a0+rocm10.4.0a20261204, CPU device, fake process group; **no** GPU
collectives). Among the 24 rejected recipes, 20 failed expert rank divisibility
and four failed dense rank divisibility.

Source bindings: [Megatron dense/expert groups](https://github.com/NVIDIA/Megatron-LM/blob/d3528a21301db2d12e92912b3ec025dc8a2ed4d6/megatron/core/parallel_state.py#L780-L811),
[Megatron batch sizing](https://github.com/NVIDIA/Megatron-LM/blob/d3528a21301db2d12e92912b3ec025dc8a2ed4d6/megatron/core/num_microbatches_calculator.py#L324-L354),
[TorchTitan device meshes](https://github.com/pytorch/torchtitan/blob/73a0e6979dd10b6b1904098eb3c8f62c18ab87ce/torchtitan/distributed/parallel_dims.py#L136-L158),
[TorchTitan batch sizing](https://github.com/pytorch/torchtitan/blob/73a0e6979dd10b6b1904098eb3c8f62c18ab87ce/torchtitan/train.py#L195-L215).
