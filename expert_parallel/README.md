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

### Does a gradient return to its source token?

For a dropless, token-choice MoE with fixed parameters and no batch-dependent loss, `y[t] = f(x[t])`. The input Jacobian is block diagonal: differentiating `dot(v, y[t])` gives **exactly zero** at every other input token, including those on another EP rank. The expert function, scoring rule and parameter names need not match across backends. This is a necessary property, not an oracle for the diagonal blocks: routing each token consistently to the wrong expert could still pass.

[`locality.py`](locality.py) binds **one real MoE layer**. Megatron uses the Primus model builder and all-to-all dispatcher; TorchTitan materializes the first registry MoE on each GPU and shards its experts with native `ExpertParallel` (not the full trainer or a Turbo patch). On two ranks with distinct BF16 inputs, it checks a single random cotangent at rank 0, token 3 out of 32 per rank, and requires a finite nonzero gradient there and finite outputs everywhere. Rolling returned outputs by one token must fail. Frozen weights, eval mode; no optimizer, capacity drops, stochastic routing or auxiliary gradients. This does not test weight gradients or establish that all tokens or schedules are correct.

The [two-rank records](locality-mi355x.jsonl) include 20 unmodified Megatron bindings and six TorchTitan bindings with zero off-target gradient, including Kimi's latent MoE and the learned-router V4 Flash layer (not hash routing). The known LFM2 setup error is separate: its three-layer prefix reached the oracle only after removing the obsolete `moe_use_legacy_grouped_gemm` keyword on a scratch copy. Injecting a one-token roll produced off-target maxima `0.5234375` (Mixtral) and `3.171875` (GPT-OSS), with zero target gradient in both cases. Megatron inputs in those records are shallow builder fixtures, **not** claims that a full model fits. `base` names an experiment in [`megatron-inputs.jsonl`](../model_smoke/megatron-inputs.jsonl); set `exp_name` to the case stem, `model` to the case filename, and merge the recorded overrides into `modules.pre_trainer.overrides`. Use the [pinned image and environment](../model_smoke/README.md#reproduce-a-model-check), exposing two GPUs. For example:

```bash
torchrun --standalone --nproc-per-node=2 expert_parallel/locality.py megatron mixtral_8x7B_v0.1.yaml
torchrun --standalone --nproc-per-node=2 expert_parallel/locality.py torchtitan gpt_oss/20b --rotate  # expected failure
```

A timing control repeated the Mixtral 8×7B and GPT-OSS 20B checks once alone on the two devices and once with a separate continuous 4096×4096 BF16 GEMM on each. The off-target maximum stayed zero, with the same target norms (`9.14584`, `42.13055`). One launch per condition per model cannot exclude a rare race; contention is not part of the mathematical specification.

### Does scratch initialization erase prior storage?

For fixed RNG state, initialization after `to_empty` must not depend on what was in the allocation. [`router_init.py`](router_init.py) prefills the **actual router parameters** with two different finite patterns, resets the RNG before each initialization, and compares both parameter values and unordered top-k expert sets on the same eight inputs. Opposite ramps, not a constant shift, expose stale bias even through softmax. This contract is about training from scratch, not checkpoint loading.

At the pinned TorchTitan revision, the [router initializer](https://github.com/pytorch/torchtitan/blob/73a0e6979dd10b6b1904098eb3c8f62c18ab87ce/torchtitan/models/moe/moe.py#L357-L358) writes the gate weight but not its optional bias. **GPT-OSS 20B and 120B:** only `gate.bias` differed; all 8/8 token route sets changed for each flavor. Zeroing only the bias restored identical routes (0/8). Llama 4 16E and 128E, which use no gate bias, passed unmodified. The earlier CE smoke explicitly zeroed this bias; it was not evidence of correct initialization.

The full 24-layer **Primus GPT-OSS-20B trainer** also retained a sentinel in every bias: at entry to `GptOssModel.init_weights`, fill each `block.moe.router.gate.bias` with `3.5`; call the original initializer and re-read the live parameters. Both EP2 ranks retained **16/16 local elements in every layer**. Zeroing just those biases at that point allowed one mock training step (loss `12.43681`, gradient norm `18.2743`). This demonstrates missing writes, not a natural failure rate, a convergence comparison or a ROCm-specific defect. Trainer settings: shipped MI355X BF16 recipe, EP2, local batch 1, sequence 128, mock data, compile/checkpoint off.

```bash
python expert_parallel/router_init.py gpt_oss/20b     # expected exit 1
python expert_parallel/router_init.py llama4/17bx16e # passing control
```

### A separate dtype finding, reproduced inside training

Primus labels its [DeepSeek combine patch](https://github.com/AMD-AGI/Primus/blob/462ae1552236ae7329d449e70c418ed8659e4a56/primus/backends/torchtitan/patches/dsv3_v022_perf_patches.py#L88-L149) a BF16 weighted sum. In a one-GPU smoke and a real **27-layer DeepSeek-V3-16B, EP2** Primus trainer, the multiply actually consumes BF16 expert outputs and **FP32 gate scores**, producing FP32. [`observe_combine.py`](observe_combine.py) reads the actual multiply, not the dtype of the final residual. The trainer intermediate `[128,6,2048]` is 6 MiB, not 3 MiB in BF16. Both Turbo-on and Turbo-off runs finished two AdamW steps. This is a dtype/temporary-size discrepancy, **not** evidence of wrong routing, incorrect loss, or a measured peak-HBM or speed regression.

Repair control on an isolated copy: change only `top_scores.reshape(...)` in that multiply to `top_scores.to(routed_output_unsorted.dtype).reshape(...)`. The smoke and the Turbo-off trainer then observe BF16, and the repaired routed layer still passes the numerical oracle. The three trainer runs are smoke checks, not a same-seed convergence comparison. No upstream files were modified.

### Transfer check: one patch, two independent verdicts

Freeze the [one-line score cast](cast-scores.patch) against Primus `462ae155` and TorchTitan `73a0e697`. The earlier repaired layer ran **empty-owner** traffic (7 active experts). For the repaired candidate, reserve **all-expert** traffic (64 active, 12 and 14 source tokens across two ranks); the stock path on that traffic was already known. This tests a change in workload, not an increase in node count. Both arms use seed 81, the same shape, routes and cotangents.

Gate before comparing: observe exactly one `[local_tokens,6,2048]` weighted multiply per EP2 rank, with BF16 routed values, scores and product. Separately require the existing route, dispatch, FP32 output/gradient and EP1/EP2 agreement checks at their original tolerances. `product_bytes` is the logical size of that tensor, not allocator peak. A missing multiply cannot satisfy the dtype gate; an incomplete launch without `MOE_RESULT` is inconclusive.

| [Recorded replay](combine-transfer-mi355x.jsonl) | Multiply (rank 0 / rank 1 product size) | Semantics at EP2 | Exit |
|---|---|---|---:|
| One-GPU smoke: stock → cast | FP32 → BF16; 2,560 → 1,280 bytes | Not tested | 1 → 0 |
| EP2 stock | FP32, 576 / 672 KiB | Pass; worst expert-gradient relative L2 0.485% | 1 |
| EP2 cast | BF16, 288 / 336 KiB | Pass; output relative L2 0.469%, worst expert-gradient relative L2 0.485% | 0 |
| EP2 cast + injected half W1 gradient | Same BF16 product | Fail; output unchanged, worst expert-gradient relative L2 50.05% | 1 |

The cast transfers the dtype and halves **product bytes** in these configurations. Peak allocated/reserved HBM, step time, full-trainer update equivalence and cross-node behavior remain **unmeasured**. Do not use the instrumented forward for timing.

Replay in the pinned image below using two separate clean Primus source directories (the target is a layer, no model download). Keep `combine_witness.py` alongside the two probes. Point `TITAN` at the pinned TorchTitan checkout.

```bash
git -C "$REPAIR" apply "$VERIFY/expert_parallel/cast-scores.patch"  # scratch copy of STOCK
for p in "$STOCK" "$REPAIR"; do
  PYTHONPATH="$p:$TITAN" python "$VERIFY/expert_parallel/observe_combine.py" --smoke
  PYTHONPATH="$p:$TITAN" torchrun --standalone --nproc-per-node=2 "$VERIFY/expert_parallel/check.py" \
    deepseek_v3 --kernel turbo --traffic all --check-combine
done
```

The stock commands intentionally exit 1 (run without `set -e`). Add `--fault halve-w1-grad` to the repaired layer command to reproduce the semantic rejection with a passing dtype witness.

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
