# Check the boundary a training smoke cannot see

All GPU observations below used random weights and fixed synthetic inputs on CRS node 198, at most two MI355Xs. Use the [image and source pins](README.md#reproduce-a-model-check): Primus `462ae155`, Megatron `d3528a21`, TorchTitan `73a0e697`, image `725f5efc888c`. [Records](contracts-mi355x.jsonl) contain run metrics, controls and log digests. [Megatron fixtures](probe-inputs.jsonl) are the complete inputs to Primus, not production launches: short sequences, 4,096 output classes and either reduced depth or the explicitly named full decoder. Run from a writable scratch directory, with `$VERIFY` and `PYTHONPATH` set as in the pinned instructions. No checkpoint downloads.

The questions come from [vstack's exposure gate](https://github.com/hao-ai-lab/vstack/blob/c1398e2668e30472699f1cce08dd367135b7bde7/docs/exposure-gate.md) and its tracker (Megatron rows 4–6 and 11–12; cache identity across the serving cases). Transfer the invariant, not the bug verdict: the optimizer and attention implementations here are not the tracker implementations. Only `clip.smt2` is an algebraic proof; the other results are implementation witnesses.

## Gradient clipping

Count each **logical** gradient once: a replicated router contributes once, different experts and different slices of the same expert each contribute separately. A correct first Adam delta is a poor test of this property: rescaling the gradient can almost cancel in that update.

* **Directed optimizer check.** Put `3` on a router replica and `4,12` on the two expert owners, after the reduction boundary. All other gradients are zero. Both ranks must report `sqrt(9+16+144)=13`, and at threshold 1 their gradients must scale by `1/(13+1e-6)`. Repeat at 0.01× magnitude: norm 0.13, no clipping. This uses the real Primus-created Megatron `ChainedOptimizer.step` with unsharded Adam, not a forward/backward. The two-layer Qwen3-30B-A3B and Llama-4-17B16E EP2 bindings pass. So does **one real 128-expert Llama-4 Maverick layer** (`llama4_17B128E-clip`, FC1 `[16384,5120]` per expert); not a full Maverick trainer run.
* **TP counterexample.** Qwen3 TP2/ETP2, EP1: each FC1 weight has shape `[768,2048]` rather than `[1536,2048]`, but the optimizer master has `tensor_model_parallel=False`. The [norm filter](https://github.com/NVIDIA/Megatron-LM/blob/d3528a21301db2d12e92912b3ec025dc8a2ed4d6/megatron/core/optimizer/optimizer.py#L137-L163) treats the nonzero-rank slice as a replica. Both ranks report **5**, not 13; the tagged expert gradient on rank 1 becomes **2.4**, not **0.9231**. Marking just this one physical shard on its optimizer master restores both controls. [`clip.smt2`](../expert_parallel/clip.smt2) proves the numerator identities for arbitrary nonnegative squared norms in this ownership geometry; it does not prove the implementation's metadata correct.
* **Actual backward.** [`clip_backward.py`](clip_backward.py) first inventories the same unpartitioned model's parameter sizes. After a real Megatron backward and gradient finalization at TP2, it sums FP64 squared gradients on every physical slice and just rank 0 for replicas, independently of optimizer tags. On the two-layer fixture 512 physically split tensors per rank are unmarked: norm `14.280735` vs `14.293424` reference; expert-gradient relative error after clipping `8.88e-4`. With the missing tags supplied, error is `1.14e-7`. Each reference is computed from **that run's own** gradients.
* **All 48 Qwen decoder layers** (real width, 128 experts, reduced vocabulary): 12,288 split tensors per rank lack the tag. After backward the stock optimizer norm is `95.483177` vs `95.496948`; the tag control gives `95.504617` vs `95.504624`. These are **norm-only** observations. Attempts to actually scale the full list reached TE `multi_tensor_scale` and failed at its 20,164 NVTETensor limit before Adam, including with corrected tags. That error is not an out-of-HBM result or proof of a memory leak. The discrepancy is not a claim about the EP-only preset, Megatron-FSDP, other optimizer implementations, or final model quality.

```bash
z3 "$VERIFY/expert_parallel/clip.smt2"  # unsat, unsat, sat; logical=169, stock=25
P=$VERIFY/model_smoke
torchrun --standalone --nproc-per-node=2 "$P/clip.py" llama4_17B16E-clip
torchrun --standalone --nproc-per-node=2 "$P/clip.py" qwen3_30B_A3B-clip
torchrun --standalone --nproc-per-node=2 "$P/clip.py" qwen3_30B_A3B-tp2-clip  # mismatch; exits 1
torchrun --standalone --nproc-per-node=2 "$P/clip.py" qwen3_30B_A3B-tp2-clip --mark-shard

torchrun --standalone --nproc-per-node=1 "$P/clip_backward.py" qwen3_30B_A3B-packed shapes.json
torchrun --standalone --nproc-per-node=2 "$P/clip_backward.py" qwen3_30B_A3B-tp2-clip shapes.json  # mismatch
# Repeat the last command with --mark-shards for the control. For full depth,
# append -48L to BOTH case names; use a new geometry file and --norm-only on TP2.
```

## Packed attention, not just packed targets

Change only segment A, keep B identical, and backpropagate a vector supported only on B. Under strict packing both the output change on B and the gradient into A must vanish; the gradient into B must not. [`packed_attention.py`](packed_attention.py) binds the native SFT packer **and** its runtime `PackedSeqParams` stitching to the actual first attention layer. For segment lengths 48 and 80, both effects are exactly zero on Qwen3 GQA and DeepSeek-V2-Lite MLA. With flat causal attention, off-segment gradient maxima are `0.105` and `0.237` respectively. This checks an attention layer, not the whole SFT trainer. A packed YAML with `use_packed_attention: false` deliberately permits visibility across segments; it is a control, not a bug.

```bash
for m in qwen3_30B_A3B deepseek_v2_lite; do
  torchrun --standalone --nproc-per-node=1 "$P/packed_attention.py" "$m-packed"
done
```

## Shared output heads

* **Eager head gradient.** [`mtp.py`](mtp.py) builds two DeepSeek-V4 Flash decoder layers plus one real MTP depth. For each head and valid target compute `(softmax(logits) − one_hot(label))ᵀ × hidden` in FP64. The auxiliary head predicts one position further ahead, has one fewer valid token, and weight 0.1. The combined result matches the actual output-weight gradient within 0.34% relative L2 in two directed batches; omitting the auxiliary head gives ~10% error. Decoder weights frozen here to isolate the output projection; this is not a full-weight update.
* **Deferred gradient.** [`mtp_pipeline.py`](mtp_pipeline.py) uses PP2, two microbatches, 16 experts, fusion enabled and Megatron's real non-interleaved forward/backward schedule. It pairs each head's returning logit gradient with **the activation of that call**, independently of queue order. Immediate wgrad: four products predict `main_grad` to relative L2 `1.1e-7`. Switching only `defer_embedding_wgrad_compute` on fails in the **first forward**, at `linear_q_up_proj`: a non-output `ColumnParallelLinear` tries to append to a `None` activation buffer. There is no stock deferred gradient to compare. In a diagnostic arm disabling deferral only on non-head column projections, all four backwards and the drain run, but the untied output weight's `main_grad` is **zero** (reference norm `4.704`). Do not report that latter value as an unmodified trainer outcome. No conclusion here about the default Flash recipe or a wrong pairing being the sole cause.

```bash
torchrun --standalone --nproc-per-node=1 "$P/mtp.py" deepseek_v4_flash-mtp
torchrun --standalone --nproc-per-node=2 "$P/mtp_pipeline.py" v4-pp2-immediate
torchrun --standalone --nproc-per-node=2 "$P/mtp_pipeline.py" v4-pp2-defer  # forward error
torchrun --standalone --nproc-per-node=2 "$P/mtp_pipeline.py" v4-pp2-defer --head-only  # gradient mismatch
```

## Cold checkpoint resume

[`resume.py`](resume.py) saves step 1 via TorchTitan `CheckpointManager` + DCP, then continues in memory to step 2. A **fresh process with different initial weights** loads step 1, asserts the saved step, runs the same second batch, and compares SHA-256 over every named parameter and both AdamW moments and counters. This is synchronous, same topology, fixed data and constant LR: no dataloader/RNG recovery, topology change, or async persistence claim. On full-depth Qwen3-0.6B all four digests match exactly. On one real Qwen3-30B-A3B routed layer (`--ep2`), repeat with two ranks and a fresh directory: both owners match their own distinct reference for expert weights and moments. This uses the Titan EP dispatcher, eager experts and an explicit average of the replicated router gradient, not the full distributed trainer. Resetting only the first moment after loading leaves the next forward loss unchanged but changes the second update; the checker rejects it.

```bash
scratch=$(mktemp -d)
for arm in save resume reset-moments; do
  torchrun --standalone --nproc-per-node=1 "$P/resume.py" "$arm" "$scratch"
done  # final arm intentionally exits 1
```
