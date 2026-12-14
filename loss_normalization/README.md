# One update, one global denominator

**Specification.** At the prediction/loss boundary, let the valid scalar losses
be `l[0] … l[N−1]`, with `N > 0`. Before clipping or optimizer updates,
partitioning them must give `sum(l)/N` and the same derivatives with respect
to every prediction as an unsplit batch. Ignored tokens contribute zero.

| Model of the implementation | Assumptions |
|---|---|
| TorchTitan: sum valid CE within each block; divide by the global valid count; SUM block/rank contributions. | Non-pipeline eager path. A block or rank may be fully masked, but the global batch may not. DP gradient division is disabled. |
| Megatron GPT (three-value callback): masked local loss sum and count; by default divide by the **local** count and the number of microbatches, then average dense DP gradients. | Matches the global token-mean contract when the valid count is the same in every block. With `calculate_per_token_loss=true`, SUM gradients first and divide by the global count at finalization. CP=1; excludes auxiliary/expert/MTP gradients. |
| Primus diffusion: mean MSE within a block; divide by accumulation steps; average across DP ranks. | Every rank completes all accumulation steps and every block has the same positive latent element count. |

Equal block size matters: averaging a one-element block of zeros and a
three-element block of ones gives 1/2, but the global mean is 3/4. The FLUX
contract does **not** certify ragged latents, incomplete accumulation windows,
or partial batches of unequal size. The stock dev recipe uses one accumulation
step; the two-step replay also exercises the trainer's accumulation path.

## What is actually checked

1. `model.py` is an exhaustive finite-domain check in exact rational
   arithmetic, not a proof of the trainer. It enumerates 1–2 ranks, 1–2
   microbatches per rank and 0–3 valid elements per block. Once counts are
   fixed the reduction is linear in the element losses, so checking one basis
   vector per nonempty block suffices: every element in that block has the
   same coefficient. The argument also applies to a component of its gradient.
2. `replay.py` reads the pinned Git objects and executes the original eager loss
   and scaling statements. Two real processes reduce counts/loss/gradients
   with Gloo (CPU) or RCCL (ROCm PyTorch's `nccl` backend). It compares the
   scalar and **all** prediction gradients with a monolithic log-sum-exp or
   squared-error reference. The token counts are `[[2,0],[4,3]]`; diffusion
   uses four equally sized packed tensors. Predictions are synthetic FP32.
3. `--extra-average` injects one erroneous division by the DP size. Both
   contracts must produce model witnesses and implementation mismatches.
   This is a deliberately injected fault, not a discovered upstream bug.
4. `--ragged` relaxes only the equal-size FLUX precondition. The model finds
   that in blocks of sizes 1 and 2, the first element gets weight 1/2 instead
   of 1/3. The tensor replay keeps the actual code unchanged and uses 2 and 4
   packed positions per microbatch. The FLUX check should fail and the token
   check should still pass. This does not establish that the stock recipe
   emits such batches.

### Why a correct scalar loss is not enough

[`prove.py`](prove.py) checks three obligations with Z3 in exact real
arithmetic. Counts need not be bounded by two ranks or three elements. For
two blocks with counts `n,m > 0` and sums `a,b`, the mean of the means agrees
with the global token mean iff `n=m` **or** `a/n=b/m`. The second condition
can hide the wrong gradient. A tagged valid element in a block of size `n`
gets weight `1/(n × steps × ranks)` under block averaging, versus `1/N` for
global valid count `N`. These coefficients agree iff `n × steps × ranks=N`.
Global division commutes with addition when the denominator is shared.
These are algebraic proofs, not proofs of floating-point code or collectives.

`megatron.py` checks the other side of that distinction on real tensors.
It executes the pinned [GPT loss and report](https://github.com/NVIDIA/Megatron-LM/blob/d3528a21301db2d12e92912b3ec025dc8a2ed4d6/pretrain_gpt.py#L119-L129),
[schedule division](https://github.com/NVIDIA/Megatron-LM/blob/d3528a21301db2d12e92912b3ec025dc8a2ed4d6/megatron/core/pipeline_parallel/schedules.py#L238-L245),
and [per-token finalization](https://github.com/NVIDIA/Megatron-LM/blob/d3528a21301db2d12e92912b3ec025dc8a2ed4d6/megatron/core/distributed/finalize_model_grads.py#L485-L501).
It models the effective [dense DP SUM/AVG](https://github.com/NVIDIA/Megatron-LM/blob/d3528a21301db2d12e92912b3ec025dc8a2ed4d6/megatron/core/distributed/distributed_data_parallel.py#L257-L291),
not the DDP hooks, and derives the reported token mean from the callback's
detached numerator/count pair, not by reading a trainer log.

With valid counts `[[2,0],[4,3]]`, recombining those reports gives the correct
mean `8.666667` in **both** modes. Under default normalization a valid token
in the first block receives weight `0.125` instead of `1/9`. Per-token mode
restores `1/9`. An unequal-count *global-token-mean* objective is incompatible
with the default block-mean policy; this is not evidence that a specific model
recipe generated that mask or that Megatron violates its documented policy.

```bash
uv run loss_normalization/prove.py
python3 -m torch.distributed.run --standalone --nproc-per-node=2 \
  loss_normalization/megatron.py --megatron /path/to/Megatron-LM --device cpu
```

Check all four combinations of `--ragged` and `--per-token`. Only `--ragged`
alone should emit `status=mismatch` and exit 1. A launcher failure with no
report is never a witness. The [four MI355X/RCCL records](megatron-mi355x.jsonl)
show a maximum gradient error of `0.0486111` for that counterexample and
exactly zero for the three controls. Use `--device rocm` to replay on GPU.
The [full Qwen accumulation checks](../model_smoke/accumulation-mi355x.jsonl)
exercise actual trainer/schedule backward on model logits and a tied parameter
row; they complement, rather than replace, this two-rank boundary check.

### Source → model

The [Primus pin](https://github.com/AMD-AGI/Primus/tree/462ae1552236ae7329d449e70c418ed8659e4a56)
is a public revision available in the Crusoe checkout; its `third_party/torchtitan`
gitlink is the TorchTitan pin below. Local edits and installed-package versions
are not used to resolve the slices.

- LLM: Primus [constructs the TorchTitan trainer](https://github.com/AMD-AGI/Primus/blob/462ae1552236ae7329d449e70c418ed8659e4a56/primus/backends/torchtitan/torchtitan_pretrain_trainer.py#L41-L49).
  [Llama](https://github.com/pytorch/torchtitan/blob/73a0e6979dd10b6b1904098eb3c8f62c18ab87ce/torchtitan/models/llama3/__init__.py#L113)
  and [GPT-OSS](https://github.com/pytorch/torchtitan/blob/73a0e6979dd10b6b1904098eb3c8f62c18ab87ce/torchtitan/models/gpt_oss/__init__.py#L90)
  register the same [CE implementation](https://github.com/pytorch/torchtitan/blob/73a0e6979dd10b6b1904098eb3c8f62c18ab87ce/torchtitan/components/loss.py#L15-L27).
  The replay executes its ignore index and function, the trainer's
  [local token count](https://github.com/pytorch/torchtitan/blob/73a0e6979dd10b6b1904098eb3c8f62c18ab87ce/torchtitan/train.py#L558-L573)
  and [pre-backward division](https://github.com/pytorch/torchtitan/blob/73a0e6979dd10b6b1904098eb3c8f62c18ab87ce/torchtitan/train.py#L532-L542).
- Diffusion: the [FLUX registry](https://github.com/AMD-AGI/Primus/blob/462ae1552236ae7329d449e70c418ed8659e4a56/primus/backends/diffusion/models/registrations/flux.py#L438-L447)
  builds the dev flow-matching pipeline. The replay executes its [packed-target
  MSE](https://github.com/AMD-AGI/Primus/blob/462ae1552236ae7329d449e70c418ed8659e4a56/primus/backends/diffusion/models/flux/train_pipeline.py#L189-L199)
  and the trainer's [accumulation division](https://github.com/AMD-AGI/Primus/blob/462ae1552236ae7329d449e70c418ed8659e4a56/primus/backends/diffusion/trainers/base.py#L1117-L1118).

The replay supplies the DP group and SUM/MEAN explicitly. It does not execute
FSDP/EP communication hooks, a model forward, the optimizer, or the compiled
loss; it is not E2E training or proof of convergence. Changing a model's loss
registration, backend or reduction semantics requires reviewing the binding.

## Reproduce

Use Python 3.10+, Git and PyTorch. The two trusted source clones must contain
the indicated commits, but their working trees need not be checked out at them.
No Primus install, datasets or weights are needed. From the repo root:

```bash
python3 loss_normalization/model.py
python3 loss_normalization/model.py --extra-average
python3 loss_normalization/model.py --ragged
python3 -m unittest discover -s loss_normalization

python3 -m torch.distributed.run --standalone --nproc-per-node=2 \
  loss_normalization/replay.py --primus /path/to/Primus --titan /path/to/torchtitan \
  --device cpu
```

For two allocated AMD GPUs use ROCm PyTorch, expose those two devices, and
replace `cpu` with `rocm`. Repeat with `--extra-average`. A clean replay must
exit 0 with both `passed: true`; the mutant must exit 1 **and** emit both
`passed: false` checks. A launcher exception without the complete two-check
report is inconclusive, not a counterexample. Relative/absolute tolerances for
both FP32 checks are `1e-5`/`1e-7`.

The [hardware reports](mi355x.jsonl) are the three JSON records emitted by
rank 0 (baseline, extra average, ragged). Both CPU/Gloo and MI355X/RCCL ran
all three modes. The hardware run used two isolated render devices in a
single node and image `sha256:725f5efc888c852740ad08ac6c6b1f7048b9a74b16cb40d0f5b746c5e6efe0d4`.

| MI355X result (max absolute gradient error) | Token CE | Latent MSE |
|---|---:|---:|
| Baseline | pass · 7.45e-9 | pass · 0 |
| Inject a second DP average | mismatch · 0.0474 | mismatch · 0.00537 |
| Relax the equal-size precondition | pass · 7.45e-9 | mismatch · 0.00716 |

## One real FSDP2 update

[`fsdp_step.py`](fsdp_step.py) runs the pinned Primus diffusion **`FSDP2Trainer.train()`**, including its distributed sampler, FLUX flow-matching loss, two microbatches per rank, deferred gradient synchronization, native sharding and AdamW. Only the denoiser and data are fixtures: the denoiser adds 64 trainable channel biases, each rank owns 32, and each of the four samples has its own fixed noise/timestep seed. No pretrained weights, clipping, decay, or model-quality claim.

With zero clean latents the noisy input is `t * noise` and the target is `noise`. The independent reference recreates those draws, packs them using pixel unshuffle, concatenates **all residual elements** and differentiates one mean square in FP64 on CPU. Immediately before the real optimizer step the probe gathers the already-reduced gradient shards; afterwards it gathers weights and checks every delta against `-lr * g / (abs(g) + eps)` (first AdamW step, zero decay). A non-negligible `eps=0.1` makes this update sensitive to gradient scale, not just sign. Neither gather implements the training reduction.

| Two MI355X, one update | Max gradient error | Max parameter-delta error | Result |
|---|---:|---:|---|
| Stock BF16, equal blocks | 8.90e-5 | 1.60e-5 | Pass |
| Stock BF16, unequal blocks | 1.23e-2 | 1.89e-3 | Mismatch with global element mean |
| Stock FP32, equal blocks | — | — | First forward raises `AttributeError`; no update |
| FP32 policy repair, equal blocks | 3.61e-9 | 1.38e-8 | Pass |
| Same repair, unequal blocks | 1.22e-2 | 1.89e-3 | Mismatch with global element mean |

BF16 absolute tolerances are `5e-4` (gradient) and `1e-4` (delta); FP32 uses `1e-7` for both; relative tolerance `1e-5`. Unequal blocks deliberately violate the equal-element-count premise. The mismatch is **not evidence that the shipped fixed-resolution recipe emits ragged batches**. Conversely the FP32 crash is a concrete compatibility failure, not a failed numerical comparison. [All five records](fsdp-mi355x.jsonl) include source edit, image and log hash. Source bindings: [FSDP2 policy and wrapping](https://github.com/AMD-AGI/Primus/blob/462ae1552236ae7329d449e70c418ed8659e4a56/primus/backends/diffusion/trainers/fsdp2.py#L110-L255), [sync control](https://github.com/AMD-AGI/Primus/blob/462ae1552236ae7329d449e70c418ed8659e4a56/primus/backends/diffusion/trainers/fsdp2.py#L346-L369), and [accumulation through optimizer step](https://github.com/AMD-AGI/Primus/blob/462ae1552236ae7329d449e70c418ed8659e4a56/primus/backends/diffusion/trainers/base.py#L1095-L1133).

Replaying the stock BF16 cases with the shared `tensor_check.compare` at `86b97d8` on two MI355Xs reproduced both maxima in each BF16 row above. Equal blocks: 0/64 gradient elements and 0/64 update elements outside tolerance (exit 0). Unequal blocks: 57/64 and 56/64 respectively (completed update and numerical report, exit 1). Each rank owned 32 parameters. This rerun did not test the FP32 arms.

To reproduce in the recorded image with two visible GPUs, a trusted Primus Git clone and a writable scratch directory:

```bash
VERIFY=/absolute/path/to/verify-infra
probe=$VERIFY/loss_normalization/fsdp_step.py
mkdir stock
git -C /path/to/Primus archive 462ae1552236ae7329d449e70c418ed8659e4a56 primus | tar -x -C stock
export PYTHONPATH="$VERIFY:$PWD/stock"
torchrun --standalone --nproc-per-node=2 "$probe"             # pass
torchrun --standalone --nproc-per-node=2 "$probe" --ragged    # numerical mismatch, exit 1
torchrun --standalone --nproc-per-node=2 "$probe" --fp32      # pre-forward exception on recorded image
```

For the FP32 control copy `stock` to `control`, change only `mp_policy = None` to `mp_policy = MixedPrecisionPolicy()` in `control/primus/backends/diffusion/trainers/fsdp2.py`, set `PYTHONPATH="$VERIFY:$PWD/control"` and repeat `--fp32` with and without `--ragged`. No edit is required for the BF16 runs. This is the native diffusion trainer update path, **not** the Megatron FLUX 535M smoke test or a full FLUX.1-dev training run.
