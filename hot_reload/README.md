# Does a hot-loaded candidate run and agree with a fresh launch?

`run.py` pairs two fresh, single-node `torchrun` launches. Cold installs B directly as part of startup; hot starts with A, evaluates it, publishes B at the drained boundary, uses `rsi-infra` to install it, evaluates B, then undoes it and reevaluates A. Both consume the same snapshotted candidate bytes. This is a correctness case for **semantics-preserving** candidates, not a service, trainer wrapper, or scheduler.

A pair emits one JSON line only if:

- cold and hot record the same per-rank B hit counts, with at least one real hit (nonowners can record zero);
- undo stops those hits and restores A's observations;
- hot B matches both A and cold B on each rank, with explicit `--atol`/`--rtol` (exact by default).

The record has candidate `sha256` and per-rank `hits`, `first_eval_s`, `first_result_s`, plus hot `publish_s` and `install_s`. Cold `first_result_s` starts before the process launch. Hot starts at the drained boundary, **before** publication, and includes publication agreement, installation, and the first synchronized evaluation. It excludes setup of the already resident A, getting to the boundary, and result serialization. Compare the slowest rank's `first_result_s` for each launch. For performance, repeat pairs, alternate `--hot-first`, and report cache conditions; a single passing pair is not a speed claim. Do not compare these numbers with whole-model or steady-state throughput.

## Two ROCm cases

Use a compatible Primus image with PyTorch, TorchAO, and its FlyDSL kernel libraries. `RSI` is a checkout of [rsi-infra `79650a6`](https://github.com/zirui/rsi-infra/tree/79650a6e09079321b158b365d6cf6e837869a0cb); `PRIMUS` and `MEGATRON` are compatible source roots. The GPU check used Primus `e7c31f8c6`, MCore `4b4acac9` sources, and two MI355Xs. From the `verify-infra` root:

```bash
export PYTHONPATH="$RSI:$PRIMUS:$MEGATRON${PYTHONPATH:+:$PYTHONPATH}"
export MOE_SKIP_IDENTITY_SORT=0
python hot_reload/run.py hot_reload/gpt_sort.py "$RSI/rsi_infra/gpt_identity_sort.py"
python hot_reload/run.py hot_reload/flux_fp8.py hot_reload/flux_flydsl.py
```

The first uses the real Megatron sort binding on identity and reversed chunk orders, with fixed inputs, probabilities and backward. The second uses a FLUX.1 `linear1` shape (`M=16384, N=21504, K=3072`): TorchAO FP8 with a shape-specific FlyDSL forward candidate, and a backward check. Neither loads a whole model. Observations are intentionally limited to the reported output/gradient slices.

[`rocm-mi355x.jsonl`](rocm-mi355x.jsonl) records one passing pair per case on PyTorch `2.12.0+rocm7.15.0a20260727` (HIP 7.15). CPU controls, with the same `PYTHONPATH` requirement for `RSI`: `python -m unittest discover -s hot_reload -v`. They accept a candidate only executed by one rank, and reject both a no-hit candidate and a cold/hot mismatch on the other rank.

To add a case, provide a trusted Python workload with `setup(device) -> (context, evaluate, hits)` and a trusted candidate with `prepare(context) -> (apply, undo)`. `evaluate()` must replay the same logical inputs/state both within and across launches, leave no unrelated work in flight, and return small detached tensor snapshots that won't change on the next call. `hits()` counts completed candidate-path executions, not successful installs. The workload owns any state restoration and independent numerical oracle. Use `--device cpu` for CPU workloads. A successful report covers only the operations and inputs those snapshots and witnesses actually observe.
