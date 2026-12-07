# One update, one global denominator

**Specification.** At the prediction/loss boundary, let the valid scalar losses
be `l[0] … l[N−1]`, with `N > 0`. Before clipping or optimizer updates,
partitioning them must give `sum(l)/N` and the same derivatives with respect
to every prediction as an unsplit batch. Ignored tokens contribute zero.

| Model of the implementation | Assumptions |
|---|---|
| TorchTitan: sum valid CE within each block; divide by the global valid count; SUM block/rank contributions. | Non-pipeline eager path. A block or rank may be fully masked, but the global batch may not. DP gradient division is disabled. |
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
