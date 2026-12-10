# Findings and their scope

A wrong value, an objective mismatch and a failure to start training are different findings. The links below lead to pinned source, controls and run records; none of the observations alone qualifies an entire backend or identifies a ROCm driver bug.

### Wrong results on real code (no GPU needed)

| Path | Observation and discriminating control |
|---|---|
| [Primus Megatron causal SFT](target_mask/README.md) | For a padded DeepSeek V2 Lite example the non-packed path supervises pad ID `100001` instead of answer `4699`. For an exact fit it drops the answer. The packed path selects the answer on both inputs. |
| [Primus TorchTitan DeepSeek classic attention](rotary/README.md) | Casting complex frequencies to a real dtype drops sine. The identity-position control passes, but at position 1 the same-position dot is `0.290588` instead of `1`. Preserving dtype on a scratch copy restores `0.995926` (BF16). Not a verdict on native MLA. |

### Gradients and updates on MI355X

| Path | Observation and interpretation |
|---|---|
| [Megatron GPT, two-rank boundary replay](loss_normalization/README.md#why-a-correct-scalar-loss-is-not-enough) | With unequal valid counts, both modes report `8.666667`, but default block averaging gives a tagged token weight `1/8` rather than `1/9`. Per-token mode agrees with the global-token objective. Not a claim about the intended default policy. |
| [Megatron Qwen3.5-35B-A3B, all 40 text layers, EP8](model_smoke/README.md#distributed-llm-updates) | On eight MI355Xs, 836 valid tokens in 16 uneven blocks, default block averaging yields **112.45%** relative L2 error on an output-row gradient vs the global-token objective, but only **0.40%** error against the mean-of-means prediction (both distances normalized by the global reference norm). The actual first Adam delta differs from the global-token reference by **78.78%**. With per-token normalization the errors are **0.0088%** and **0.130%**. Each reference uses that run's own logits/hidden states. This is an objective mismatch, not evidence the shipped recipe generates such masks or that expert gradients are wrong. |
| [Native Primus FSDP2 diffusion trainer](loss_normalization/README.md#one-real-fsdp2-update) | On the stock BF16 path, equal-size synthetic latents pass the independent gradient **and** update oracle. Unequal latent widths change the weights: max errors `0.01229` and `0.00189` respectively. This demonstrates the equal-size precondition at a real optimizer boundary, not a bug in fixed-resolution FLUX training. |

### Trainer and model smoke findings on ROCm

| Path | First observed failure and control |
|---|---|
| [Primus TorchTitan GPT-OSS router initialization](expert_parallel/README.md#does-scratch-initialization-erase-prior-storage) | After `to_empty`, same seed but different finite storage contents change all 8/8 tested route sets in both 20B and 120B. Only `gate.bias` survives the initializer; zeroing it restores agreement. Confirmed all 24 layers in the real 20B EP2 trainer. Scratch initialization, not checkpoint loading or an observed rate of training failures. |
| [Primus TorchTitan DeepSeek “BF16 combine”](expert_parallel/README.md#a-separate-dtype-finding-reproduced-inside-training) | BF16 routed outputs multiplied by FP32 gate scores actually produce FP32. Reproduced in a 1-GPU smoke and at the multiply in the real 27-layer EP2 trainer, with and without Turbo. The `[128,6,2048]` product occupies 6 MiB rather than 3 MiB. Casting only the scores on a scratch copy restores BF16; the corrected trainer completes two steps and the layer still meets its expert-gradient contract. This contradicts the patch's dtype claim, not MoE routing correctness; no peak-memory savings measured. |
| [Qwen3.5-35B-A3B, EP2 vs EP8](model_smoke/distributed-mi355x.jsonl) | With unsharded Adam state the two-rank run reached `trainer.optimizer.step()` and exhausted HBM inside fused Adam. The same full-depth model and update oracle fit at EP8. Forward/backward fitting on two GPUs does not establish that training fits, and a two-card OOM is not a single-node exclusion. |
| [Native diffusion, FP32, two ranks](loss_normalization/fsdp-mi355x.jsonl) | Primus passes `mp_policy=None` to `fully_shard`. In the recorded PyTorch `2.12.0+rocm10.0.0` image the first FSDP pre-forward reads `mp_policy.param_dtype` and raises `AttributeError`; zero steps. Replacing only `None` with `MixedPrecisionPolicy()` on a scratch copy gives a passing FP32 update. Unmodified BF16 also passes. Not shown to be ROCm-specific. |
| [Megatron FLUX 535M](model_smoke/flux535m-mi355x.json) | The default TE path rejects inherited attention flags; after clearing them the single-stream FC2 projection raises `HIPBLASLT Error: 6` before completing forward. The local implementation completes two Adam iterations. No independent parameter-delta oracle in this smoke. |
| [TorchTitan Qwen3-0.6B](model_smoke/primus-torchtitan-trainer.jsonl) | Turbo/AITER rejects FP32 Q/K with BF16 V before step one. Native SDPA completes two measured AdamW updates. |
| [Megatron LFM2 and depth proxies](model_smoke/primus-megatron-trainer.jsonl) | LFM2 setup reads the absent `moe_use_legacy_grouped_gemm`; a compatibility edit allows two iterations. Separate DeepSeek V3/V4 proxy attempts fail on invalid recompute layer IDs and missing `torch.jit.script`, respectively. Completed proxy attempts and their effective settings are recorded separately. |
| [V4 Flash eager](model_smoke/flash-eager-mi355x.json) and [MiniMax](model_smoke/primus-megatron-trainer.jsonl) | V4's eager 43-layer forward exhausts HBM; the [same decoder geometry with Triton](model_smoke/flash-trunk-mi355x.jsonl) passes the CE/gradient check. MiniMax's 62-layer OOM is not contradicted by a passing four-layer proxy. These are capacity observations; a separate allocation cutoff is inconclusive. |

The [layout inventory](single_node/README.md) also identifies 24 preset defaults incompatible with eight ranks. This is a static necessary-condition check, not 24 failed GPU launches. Deliberately injected faults such as `--extra-average` are checker controls, not discovered upstream defects.
