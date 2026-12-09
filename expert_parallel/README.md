# Does expert parallelism preserve a routed MoE layer?

For fixed weights and inputs, give each selected `(token t, expert e)` a distinct identity. Without capacity drops, that copy must arrive **once** at `owner(e)`. The weighted expert result must return to `t`, not just to the right rank. For the post-expert scoring used here,

```
y[t] = sum(s[t,e] * expert[e](x[t]) for e in top_k(t))
L    = sum(dot(dy[t], y[t]) for all source tokens t)
```

Splitting experts and tokens must leave `y[t]` and every routed expert's `dL/dW` unchanged up to roundoff. An unselected expert's gradient must be exactly zero. Distinct `dy[t]` matter: summing all outputs with identical weights can hide a token swap in backward.

**What is proved:** [`dispatch.smt2`](dispatch.smt2) checks that exchanging four source/owner buckets and reversing the exchange are mutual inverses on every valid route index. The four lengths are arbitrary nonnegative integers (empty buckets allowed). This is a proof about the unpadded index map, not the Triton padding kernel, RCCL, routing scores or numerical gradients.

**What is run:** [`check.py`](check.py) takes the routed branch of **one registry-width layer**, not a shortened expert MLP. Qwen3-30B-A3B has 128 experts, top-8, hidden/intermediate 2048/768; DeepSeek-V3-16B has 64, top-6, 2048/1408. Each rank first runs EP1 on the same global batch, then the same weights with native TorchTitan EP2 all-to-all and distinct local inputs. Expert gradients come from real backward, **without a test-supplied gradient reduction**.

| Boundary | Independent check |
|---|---|
| Gate | One-hot input features prescribe tie-free top-k logits. Compare IDs as sets, their associated scores against FP64 softmax (including the model's selected-score normalization), and exact per-source counts. |
| Dispatch | Inspect the actual input to each owner's expert module **after** communication and padding. Compare the multiset of nonzero token tags in each expert segment to its specified tokens. Padding has tag zero. The all-expert traffic exercises every weight shard; in the empty-owner case 129 tokens on source 0 cross the dispatch kernel's 128-row boundary. |
| Combine and backward | Independently evaluate the selected SwiGLU MLPs in FP32, accumulate directly by original token and differentiate against fixed token-specific cotangents. Compare the whole returned tensor and each expert's W1/W2/W3 gradients to this reference **and** directly between EP1 and EP2. Gate-score absolute tolerance `1e-6`; output and worst per-expert/matrix gradient relative L2 `<2.5%` with BF16 compute. |

[Hardware evidence](mi355x.jsonl) includes exact send matrices, error metrics, negative controls, log hashes and source/image pins. Mixed Qwen traffic sends `[[16,24],[8,48]]` route copies. In skewed DeepSeek traffic all 816 copies go to rank 1; rank 0 owns experts but receives no real tokens. Both pass. Rolling the returned copies by one leaves routes and dispatch correct but gives ~142% output error. Halving only W1's backward gradient leaves forward unchanged but gives 50% EP1/EP2 gradient error. These faults are injected, not backend findings.

### A separate dtype finding, reproduced inside training

Primus labels its [DeepSeek combine patch](https://github.com/AMD-AGI/Primus/blob/462ae1552236ae7329d449e70c418ed8659e4a56/primus/backends/torchtitan/patches/dsv3_v022_perf_patches.py#L88-L149) a BF16 weighted sum. In a one-GPU smoke and a real **27-layer DeepSeek-V3-16B, EP2** Primus trainer, the multiply actually consumes BF16 expert outputs and **FP32 gate scores**, producing FP32. [`observe_combine.py`](observe_combine.py) reads the actual multiply, not the dtype of the final residual. The trainer intermediate `[128,6,2048]` is 6 MiB, not 3 MiB in BF16. Both Turbo-on and Turbo-off runs finished two AdamW steps. This is a dtype/temporary-size discrepancy, **not** evidence of wrong routing, incorrect loss, or a measured peak-HBM or speed regression.

Repair control on an isolated copy: change only `top_scores.reshape(...)` in that multiply to `top_scores.to(routed_output_unsorted.dtype).reshape(...)`. The smoke and the Turbo-off trainer then observe BF16, and the repaired routed layer still passes the numerical oracle. The three trainer runs are smoke checks, not a same-seed convergence comparison. No upstream files were modified.

### Reproduce

Use the image and git revisions in the records. Put the pinned Primus and TorchTitan roots on `PYTHONPATH` and expose two MI355Xs. In `--kernel loop` the upstream eager experts run; `--kernel turbo` binds the pinned [Primus grouped GEMM](https://github.com/AMD-AGI/Primus/blob/462ae1552236ae7329d449e70c418ed8659e4a56/primus/backends/torchtitan/models/moe/moe.py) in BF16 and, for DeepSeek, its combine patch. Both bindings use the real [router and reorderer](https://github.com/pytorch/torchtitan/blob/73a0e6979dd10b6b1904098eb3c8f62c18ab87ce/torchtitan/models/moe/moe.py#L293-L555) and [EP dispatch/return hooks](https://github.com/pytorch/torchtitan/blob/73a0e6979dd10b6b1904098eb3c8f62c18ab87ce/torchtitan/distributed/expert_parallel.py#L89-L193).

```bash
uvx --from z3-solver==4.15.4.0 z3 expert_parallel/dispatch.smt2  # sat, unsat
python expert_parallel/observe_combine.py --smoke               # 1 GPU: original exits 1 with a dtype observation
torchrun --standalone --nproc-per-node=2 expert_parallel/check.py qwen3 --traffic all --kernel turbo
torchrun --standalone --nproc-per-node=2 expert_parallel/check.py deepseek_v3 --traffic empty --kernel turbo
torchrun --standalone --nproc-per-node=2 expert_parallel/check.py qwen3 --fault rotate-return  # expected mismatch
torchrun --standalone --nproc-per-node=2 expert_parallel/check.py deepseek_v3 --traffic empty --fault halve-w1-grad
```

For a trainer replay use the recorded `argv`, remapping `/src/p`, `/src/t`, `/assets` and the observer path. Put `model_smoke/observe_adam` on `PYTHONPATH` and set `WITNESS` to an unused JSONL path for sample AdamW deltas. The multiply observation is in Primus's rank-0 debug log. Only an invocation with the complete observation is a numerical/dtype verdict; import, launcher or setup failures are inconclusive.

**Portability boundary:** the reference needs `(token, expert, score)`, the expert function, and a gradient objective, not a common trainer class. A new dispatcher needs a new binding at the point where an expert actually consumes its tokens. This case does not qualify Megatron's dispatcher, DeepEP, capacity dropping, shared experts, router gradients, FP8 or expert tensor parallelism. The trainer smoke includes the production shared branch; the numerical oracle deliberately isolates routed experts.
