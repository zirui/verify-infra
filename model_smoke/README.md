# Does the loss contract survive a real model forward and backward?

The [loss contract](../loss_normalization/README.md) is about the gradient of
the objective, not the model name. Here we start **upstream** of that boundary:
materialize a real, random-initialized BF16 model, run actual layers, intercept
its logits, and compare the scalar and backward signal to an independent CE
on the *same* logits. This catches mask/reduction errors; it cannot tell whether
the model produced the right logits. An optimizer iteration is reported separately.

See the [complete coverage table](coverage.md), including model bindings with no
runtime evidence. A row is not a qualification of every preset or precision variant.

| Backend | Evidence on MI355X |
|---|---|
| [TorchTitan model checks](torchtitan-mi355x.jsonl) | 24 full-depth runs, **13 distinct flavors**. Qwen3 0.6/1.7/4/8/14/32B and 30B-A3B; DeepSeek-V3 16B; Llama 3.1 8/70B; GPT-OSS 20/120B; Llama 4 Scout. Thirteen used Primus patches; eleven also ran the upstream path. Qwen3-30B-A3B is a registry extra, not a shipped MI355X TorchTitan recipe. |
| [Megatron model checks](megatron-mi355x.jsonl) | 26 full-depth configurations: Qwen2.5 0.5/3/7/14/32/72B; Qwen3 0.6/4/8/14/32B and 30B-A3B; DeepSeek-R1-Distill-Qwen-1.5B and V2 Lite; Llama 2 7/13/70B, Llama 3 and 3.1 8/70B, Llama 3.2 1/3B and Llama 3.3 70B; Mixtral 8×7B; GPT-OSS 20B. Shallow checks are separate: the 4-layer V4 Flash prefix and the official 4-layer Qwen3-235B-A22B preset. |
| [Gradient accumulation](accumulation-mi355x.jsonl) | Two unequal microbatches. TorchTitan's actual Qwen3-0.6B `Trainer.train_step` (13+5 targets) matched FP64 CE, with optimizer/scheduler stubbed. In Megatron Qwen2.5-0.5B (17+91 targets), the real DDP finalizer's tied weight-row gradient differed by **0.039%** in relative L2 from the global-token oracle, versus **166%** from a mean of microbatch means. One rank; this checks accumulation, not inter-rank communication. |
| [Megatron Adam iterations](megatron-adam.jsonl) | Full Qwen2.5-0.5B, Qwen3-0.6B and DeepSeek-V2 Lite: two iterations each at `lr=2e-5`. Zebra-Llama 3B and 8B: two iterations each with the stock Mamba/MLA stack. All five used mock data and had no NaN or skipped iterations. V2 Lite used 279.56 GiB in the second optimizer iteration; a 60.7 GiB no-optimizer forward/backward does not predict training memory. |
| [DeepSeek V4 Flash decoder](flash-trunk-mi355x.jsonl) | **All 43 decoder layers** and 256 experts, EP8/PP1, original compression schedule, 256 tokens/rank. With Triton v2 attention, all eight ranks passed the masked CE and logit-gradient checks; maximum token CE error `1.91e-6`, masked gradients exactly zero, peak `156.16 GiB`/rank. The [same geometry with eager attention](flash-eager-mi355x.json) exhausted HBM in CSA. No MTP, optimizer, or data-parallel parameter-gradient synchronization; per-rank parameter counts include replicated weights and must not be summed. |

### What constitutes a pass
* **TorchTitan:** two 16-token sequences, 13 and 5 valid targets. FP64
  `logsumexp − gather` oracle versus the backend's FP32 sum over BF16 logits.
  Scalar absolute tolerance `3e-5`; every logit gradient `atol=2e-8`,
  `rtol=0.005`; ignored positions exactly zero. Every named parameter received
  a finite gradient norm (individual experts may get zero). Maximum measured
  scalar error: `1.29e-6`. 120B and Scout discard each leaf gradient **after**
  measuring it; neither result is a claim that Adam fits on one card.
* **Megatron:** normally 128 positions (32 for Qwen2.5-72B, the Qwen3 four-layer proxy and Llama 70B; 256 for V4 Flash); every third
  target masked. Real Primus model builder → `pretrain_gpt.forward_step` →
  Megatron forward/backward schedule. Independent FP32 CE versus every token
  loss (`atol=3e-4`), every logit gradient (`atol=1e-8`, `rtol=0.006`),
  detached report numerator/count, exact zero on masked rows, and a finite
  nonzero embedding gradient. This is not a hidden-layer or router oracle.
* **Configuration matters:** short synthetic inputs, random weights, no
  pretrained checkpoint or convergence test. The Megatron 0.5B/0.6B shapes
  specialize existing Primus presets. V2 Lite's single-card oracle uses
  MLA; the stock example can select classic attention. GPT-OSS uses BF16,
  not released MXFP4 weights; Megatron uses plain RoPE, not long-context
  YaRN. TorchTitan's GPT-OSS router biases were explicitly zeroed after
  `to_empty`. Scout uses BF16 expert matmuls. TorchTitan DeepSeek classic
  attention and native MLA are different implementations, not two identical
  16B graphs. Static [recipe layouts](../single_node/) do not certify any of
  these kernels, precision variants or model quality.
  The Qwen2.5-72B probe peaked at 271.08 GiB allocated without an optimizer.
  Megatron's core RMSNorm epsilon and the Llama 3.2 RoPE scaling factor can
  differ from released checkpoint configurations even when parameter shapes match.
  The Qwen3-235B-A22B four-layer proxy materialized 11.196B parameters, with
  128 experts and top-8 routing. Its `--fp32router` run used RMSNorm epsilon
  `1e-6` and FP32 routing; the default run used `1e-5` and the default router
  dtype. Neither exercised SFT, LoRA, or the full 235B model.

### Reproduce a model check
Use an allocated MI355X, a ROCm PyTorch image with the dependencies of the
pinned sources, and a writable scratch directory (including kernel caches).
The one-card runs used image ID
`sha256:725f5efc888c852740ad08ac6c6b1f7048b9a74b16cb40d0f5b746c5e6efe0d4`,
PyTorch `2.12.0+rocm10.0.0`, HIP `7.15.26333`. No scheduler, remote path,
model weights or service credentials are required by the verifiers.

```bash
# Point to clean checkouts; expose one GPU for the single-rank probes.
export VERIFY=/path/to/verify-infra
export PRIMUS_PATH=/path/to/Primus  # 462ae1552236ae7329d449e70c418ed8659e4a56
export MEGATRON_PATH=$PRIMUS_PATH/third_party/Megatron-LM  # d3528a21301db2d12e92912b3ec025dc8a2ed4d6
export TITAN=$PRIMUS_PATH/third_party/torchtitan  # 73a0e6979dd10b6b1904098eb3c8f62c18ab87ce
export PYTHONPATH=$PRIMUS_PATH:$MEGATRON_PATH:$TITAN${PYTHONPATH:+:$PYTHONPATH}
cd "$(mktemp -d)"
python "$VERIFY/model_smoke/torchtitan_model.py" qwen3 0.6B primus
python "$VERIFY/model_smoke/torchtitan_model.py" qwen3 0.6B upstream
python "$VERIFY/model_smoke/torchtitan_step.py"
jq -c 'select(.exp_name == "deepseek_v2_lite")' "$VERIFY/model_smoke/megatron-inputs.jsonl" > case.yaml
CUDA_DEVICE_MAX_CONNECTIONS=1 torchrun --standalone --nproc-per-node=1 "$VERIFY/model_smoke/megatron_model.py" case.yaml
```

Each [Megatron input](megatron-inputs.jsonl) is a complete JSON-compatible
Primus YAML experiment. Select `deepseek_v2_lite--train` and pass `--check train`
for two real Adam iterations, or `qwen2.5_0.5B--tokens` with `--check weight-row`
for the parameter-gradient oracle.
For the full Flash decoder, select `deepseek_v4_flash--43L-ep8-triton` and
change `--nproc-per-node=1` to `8`. Its eight observations belong to one run.
For the GPT-OSS-120B and Scout TorchTitan model checks, add
`--release-leaf-grads` to reproduce their measured memory policy.
The optimizer run builds the backend's mock-data C++ helper (`make` in the
scratch Megatron checkout). Run each case in a fresh process: backend patches
are process-global. A launcher or compiler exception is not a numerical
counterexample. The JSONL files contain observations, not expected throughput.

### Full-depth MoE replay with two expert shards

On two MI355Xs, replay the named [Megatron inputs](megatron-inputs.jsonl) with only `expert_model_parallel_size=2`, `global_batch_size=2` and `moe_token_dispatcher_type=alltoall`. Use `torchrun --standalone --nproc-per-node=2 .../megatron_model.py case.yaml`. Both ranks passed the per-token CE and logit-gradient oracle (128 positions, 85 valid per rank); maximum per-token loss error `9.54e-7`, masked logit gradients exactly zero in every run.

| Input (`exp_name`) | Decoder layers | Max logit grad abs error | Peak allocated GiB/rank (max) |
|---|---:|---:|---:|
| `deepseek_v2_lite` | 27 | 1.57e-5 | 33.07 |
| `gpt_oss_20B` | 24 | 1.59e-5 | 43.09 |
| `mixtral_8x7B_v0.1` | 32 | 1.64e-5 | 90.46 |
| `qwen3_30B_A3B` | 48 | 1.53e-5 | 60.28 |

These are full forward/backward runs without optimizer steps. Their reference uses the model's own logits; [the separate MoE check](../expert_parallel/README.md#does-a-gradient-return-to-its-source-token) probes the input gradient at an actual routed layer instead.

### Official Primus trainer checks
[Eight-rank Megatron](primus-megatron-trainer.jsonl) records the actual command
arguments, recipe, effective dimensions, source revisions, image, optional
source edit, metrics per step and errors. The eight MI355Xs were on one node.
Inputs were random weights and mock tokens. Runs finished on the complete
40-layer **Qwen3.5-35B-A3B text stack**, 27-layer **DeepSeek V2 Lite with MLA**,
Qwen3-30B-A3B, GPT-OSS-20B, Mamba 370M, Mixtral 8×7B, and several Llama
variants. Llama 4 Scout is text-only. The official **8-layer V4 Flash proxy**
on unmodified sources reached losses `11.89513, 11.86247` and gradient norms
`4.499, 4.877`. This is separate from the four- and 43-layer gradient oracles.
The LR column is the *logged* scheduler LR; two completed iterations do not
establish two nonzero parameter deltas when the final logged LR is zero.

To reproduce an eight-rank row, start in its Primus checkout on an allocated
node in the recorded image, with Megatron at the recorded gitlink. Export
`PRIMUS_TP=1 PRIMUS_PP=1 PRIMUS_EP=8 PRIMUS_SEQ_LENGTH=256 PRIMUS_MAX_POSITION_EMBEDDINGS=256`
and execute the row's `argv` as an argument list. For the official V4 proxy
use the upstream `examples/deepseek-v4/run_deepseek_v4_flash_proxy.sh`, with
`PRECISION_TYPE=BF16 TRAIN_ITERS=2 PRIMUS_SEQ_LENGTH=512 PRIMUS_NUMA_BIND=0`;
its recipe copy used `NullTokenizer` and `vocab_size=129279` (EOD adds one).
Source edits and later-revision results are explicitly marked. In particular:
* LFM2 failed with the unmodified pins. Its separate compatibility run removes
  the obsolete `moe_use_legacy_grouped_gemm` argument from the pinned layer specs.
* The pinned GPT-OSS trainer disables sliding windows and enables a shared
  expert; the later-revision control restores alternating local attention and
  removes the shared expert. Neither result checks released weights.
* GLM-5, Kimi, Grok-2, MiniMax and DeepSeek V3 proxy runs are labeled as such.
  A successful four-layer MiniMax does not negate an actual 62-layer OOM.

[Single-rank TorchTitan](primus-torchtitan-trainer.jsonl) ran the actual Primus
CLI, mock dataloader and AdamW on Qwen3-0.6B, Qwen3-1.7B and Llama 3.1-8B
using native SDPA. Each run has two nonzero measured parameter changes and
two trainer metric rows. The Qwen3 Turbo/AITER attempt failed **before** its
first step: FP32 Q/K and BF16 V did not form an accepted input. A standalone
Turbo model oracle passing under different precision settings does not
contradict that trainer failure. `argv` records the mount-relative CLI; remap
`/src/Primus`, `/src/titan` and `/assets` to your own checkouts/tokenizer.
For Llama the mock run used TorchTitan's test tokenizer. To collect parameter
deltas on a rerun, prepend `model_smoke/observe_adam` to `PYTHONPATH` and set
`WITNESS` to a new JSONL output path. The hooks read selected parameters
immediately before and after the real optimizer call.

The [FLUX 535M diffusion trainer](flux535m-mi355x.json) completed two Adam
iterations with the shipped `transformer_impl=local` option. Both logged an
LR of `1e-4` and no skips or NaNs. Step 1 logged a zero gradient norm and
no loss; step 2 logged loss `0.9950534` and gradient norm `1.251`. No
parameter deltas were measured. The default Transformer Engine implementation
did **not** finish its first forward. With the image's inherited `NVTE_FLASH_ATTN=0`, the auto
attention backend rejected the configuration. Unsetting `NVTE_FLASH_ATTN`,
`NVTE_FUSED_ATTN`, and `NVTE_UNFUSED_ATTN` allowed the 535.3M model and
optimizer to initialize, but the single-stream block's MLP output projection
raised `HIPBLASLT Error: 6` on synthetic 256px inputs. Requesting rocBLAS
also hit the same hipBLASLt path. Select `flux_535m--train` (default) or
`flux_535m--local` (control), unset the three flags and use `--check train`.
No token-CE oracle applies to this diffusion run.
This is distinct from the [FLUX.1-dev loss-boundary replay](../loss_normalization/).

### Distributed LLM updates

[Single-node MI355X records](distributed-mi355x.jsonl) separate three questions. A successful trainer invocation is not automatically a numerical check; a check on one parameter row is not an oracle for every trainable tensor.

* **Megatron.** `--check update-row` reuses the `weight-row` probe. On rank `r` two distinct microbatches have `17+r` and `91-2r` valid targets. One vocabulary ID is a target but never an input. For its final projection row the independent gradient is `sum((p_id - is_target_id) * hidden) / global_valid_count` over all valid tokens on all ranks. This also works with a tied embedding. Compare the real DDP-finalized `main_grad`, then step the actual optimizer and compare the BF16 weight delta to the rounded first-step Adam prediction. No clipping/decay; `lr=0.002`, `eps=0.01`. Relative L2 gates are 1.2% for the row gradient and 5% for its delta; the mean-of-means control must be distinguishable. TP/PP/CP are 1; the head is replicated even when experts are sharded. This is not an expert-gradient oracle. Separate `--check train` rows run Primus pretraining with its mock dataloader; metrics are read from the last rank's debug log, not inferred from exit code.
* **TorchTitan.** The real Primus trainer ran two steps with two DP shards, mock inputs, sequence length 128 and Turbo disabled. The existing read-only AdamW hook records a nonzero rank-0 shard change at each step. These are observed updates, not an independent global-token reference. The Qwen test tokenizer assets were reused for mock inputs, including DeepSeek; no tokenizer/model quality claim.
* **Native PyTorch.** [`native_fsdp.py`](native_fsdp.py) uses the pinned upstream TorchTitan **model definitions only**. PyTorch `fully_shard` wraps every block and the root; the trainer, reduction scaling and AdamW call are not TorchTitan's. For ranks with 29 and 15 valid targets, it checks the reduced output gradient and the first FP32 parameter delta against an FP64 row reference (relative L2 <1.5% for each). Read only the row on its owner shard and broadcast that row; do not all-gather the vocabulary matrix to check a single row. BF16 compute, FP32 reduction and master weights, one update, no weight decay. The DeepSeek path supplies its registered flex-attention mask. No backend source edits or checkpoints are required.

Use the Primus, Megatron and TorchTitan revisions and ROCm image above, two (or eight) visible MI355Xs and a writable scratch directory. Inputs are random weights and synthetic tokens. For example:

```bash
log="$VERIFY/model_smoke/distributed-mi355x.jsonl"
jq -c 'select(.run == "qwen35-ep8") | .experiment' "$log" > case.yaml
CUDA_DEVICE_MAX_CONNECTIONS=1 torchrun --standalone --nproc-per-node=8 \
  "$VERIFY/model_smoke/megatron_model.py" case.yaml --check update-row
# Select qwen35-blocks for the expected mismatch, not a launch error.
torchrun --standalone --nproc-per-node=2 "$VERIFY/model_smoke/native_fsdp.py" llama3 8B
```

For the TorchTitan trainer rows, replay `argv` with `/case/p`, `/case/t` and `/assets` remapped to the pinned source trees and tokenizer cache. Set `PYTHONPATH` and `WITNESS` as in the single-rank instructions. The JSONL includes run exit codes and SHA-256 hashes of the measured logs.
