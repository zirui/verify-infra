# Coverage by resolved Primus model

One row per backend/model binding, not per precision or YAML. The ratio is
rank-admissible / trainer presets at the pinned defaults on eight GPUs.
Hardware columns refer to the measured short-run configurations, not to
all YAMLs in a row. A dash means **not measured here**, not that the model
cannot fit. Additional shapes not bound by a shipped MI355X recipe are listed last.

| Backend | Model | Layouts | MI355X model/gradient oracle | MI355X trainer |
|---|---|---:|---|---|
| megatron | `deepseek_r1_distill_qwen_1.5B.yaml` | 1/1 | full F/B; DP2 output-row check | 1 probed Adam step |
| megatron | `deepseek_v2.yaml` | 0/2 | — | — |
| megatron | `deepseek_v2_lite.yaml` | 5/5 | full F/B | 2 Adam iterations; full recipe: 2 iters |
| megatron | `deepseek_v3.yaml` | 0/2 | — | 4L proxy: 2 iters; failed: setup |
| megatron | `deepseek_v4_flash.yaml` | 0/2 | 4-layer prefix; 43-layer eager forward OOM; 43-layer trunk F/B (EP8, no MTP) | 8L proxy: 2 iters; 8L proxy: 2 iters (compatibility edit); failed: setup |
| megatron | `diffusion/flux_12b.yaml` | 7/7 | — | — |
| megatron | `diffusion/flux_12b_rope_fusion.yaml` | 1/1 | — | — |
| megatron | `diffusion/flux_535m.yaml` | 2/2 | — | 2 Adam iters (local); failed: TE hipBLASLt forward |
| megatron | `diffusion/flux_535m_fp8.yaml` | 1/1 | — | — |
| megatron | `glm5.yaml` | 0/2 | — | 4L proxy: 2 iters |
| megatron | `gpt_oss_120B.yaml` | 0/2 | — | — |
| megatron | `gpt_oss_20B.yaml` | 3/3 | full F/B | full recipe: 2 iters; full recipe: 2 iters (later revisions) |
| megatron | `grok1.yaml` | 0/2 | — | — |
| megatron | `grok2.yaml` | 0/2 | — | 4L proxy: 2 iters |
| megatron | `kimi_k2.yaml` | 1/2 | — | 4L proxy: 2 iters |
| megatron | `kimi_k3_8L_official.yaml` | 1/1 | — | Not measured; the [official-width recipe](https://github.com/AMD-AGI/Primus/blob/462ae1552236ae7329d449e70c418ed8659e4a56/examples/megatron/configs/MI355X/kimi_k3-BF16-8L-official.yaml) is sized for ≥4 nodes, despite integer-admissible EP8. |
| megatron | `kimi_k3_curve.yaml` | 1/1 | — | 24L proxy: 2 iters |
| megatron | `lfm2_8B_A1B.yaml` | 2/2 | — | failed: setup; full recipe: 2 iters (compatibility edit) |
| megatron | `llama2_13B.yaml` | 2/2 | full F/B; DP2 output-row check | 1 probed Adam step |
| megatron | `llama2_70B.yaml` | 5/5 | full F/B | — |
| megatron | `llama2_7B.yaml` | 2/2 | full F/B | full recipe: 2 iters |
| megatron | `llama3.1_405B.yaml` | 0/2 | — | — |
| megatron | `llama3.1_70B.yaml` | 2/2 | full F/B | TP8: 2 iters |
| megatron | `llama3.1_8B.yaml` | 4/4 | full F/B; DP2 output-row gradient and Adam delta | DP2: 2 iters |
| megatron | `llama3.2_1B.yaml` | 2/2 | full F/B | full recipe: 2 iters |
| megatron | `llama3.2_3B.yaml` | 2/2 | full F/B; DP2 output-row check | 1 probed Adam step |
| megatron | `llama3.3_70B.yaml` | 2/2 | full F/B | — |
| megatron | `llama3_70B.yaml` | 2/2 | full F/B | — |
| megatron | `llama3_8B.yaml` | 7/7 | full F/B; DP2 output-row check | 1 probed Adam step |
| megatron | `llama4_17B128E.yaml` | 2/2 | [one 128-expert layer: EP2 post-reduction clipping](contracts.md#gradient-clipping) | — |
| megatron | `llama4_17B16E.yaml` | 2/2 | — | full recipe: 2 iters |
| megatron | `mamba_370M.yaml` | 1/1 | — | full recipe: 2 iters |
| megatron | `minimax_m2.5.yaml` | 0/2 | — | 4L proxy: 2 iters; failed: HBM; incomplete: allocation cutoff |
| megatron | `mixtral_8x22B_v0.1.yaml` | 0/2 | — | — |
| megatron | `mixtral_8x7B_v0.1.yaml` | 2/2 | full F/B | full recipe: 2 iters |
| megatron | `qwen2.5_14B.yaml` | 3/3 | full F/B; DP2 output-row check | 1 probed Adam step |
| megatron | `qwen2.5_32B.yaml` | 2/2 | full F/B | TP2: 2 iters |
| megatron | `qwen2.5_3B.yaml` | 2/2 | full F/B | full recipe: 2 iters |
| megatron | `qwen2.5_72B.yaml` | 2/2 | full F/B | TP8: 2 iters |
| megatron | `qwen2.5_7B.yaml` | 2/2 | full F/B; DP2 output-row gradient and Adam delta | 1 probed optimizer step (not CLI) |
| megatron | `qwen3_14B.yaml` | 2/2 | full F/B; DP2 output-row check | 1 probed Adam step |
| megatron | `qwen3_235B_A22B.yaml` | 0/3 | — | — |
| megatron | `qwen3_235B_A22B_4layer.yaml` | 1/1 | official 4-layer proxy F/B (no SFT) | — |
| megatron | `qwen3_30B_A3B.yaml` | 4/4 | full F/B | full recipe: 2 iters |
| megatron | `qwen3_32B.yaml` | 2/2 | full F/B | TP2: 2 iters |
| megatron | `qwen3_4B.yaml` | 2/2 | full F/B | full recipe: 2 iters |
| megatron | `qwen3_5_35B_A3B.yaml` | 2/2 | full text stack: EP8 output-row gradient + Adam delta; block-mean counterexample | full recipe: 2 iters; EP2 unsharded Adam OOM |
| megatron | `qwen3_8B.yaml` | 2/2 | full F/B; DP2 output-row gradient and Adam delta | DP2: 2 iters |
| megatron | `zebra_llama_1B.yaml` | 1/1 | — | full recipe: 2 iters |
| megatron | `zebra_llama_3B.yaml` | 1/1 | — | 2 Adam iterations |
| megatron | `zebra_llama_8B.yaml` | 1/1 | — | 2 Adam iterations |
| torchtitan | `deepseek_v3/16B` | 2/2 | full F/B; [one routed layer: EP1/EP2 expert gradients](../expert_parallel/README.md) | DP shard 2: EP1 and EP2; 2 measured updates per run; EP2 combine dtype finding |
| torchtitan | `deepseek_v3/236B` | 2/2 | — | — |
| torchtitan | `deepseek_v3/671B` | 1/1 | — | — |
| torchtitan | `gpt_oss/120b` | 2/2 | full F/B (release grads) | — |
| torchtitan | `gpt_oss/20b` | 2/2 | full F/B | — |
| torchtitan | `llama3/405B` | 2/2 | — | — |
| torchtitan | `llama3/70B` | 2/2 | full F/B | — |
| torchtitan | `llama3/8B` | 2/2 | full F/B | 2 AdamW deltas (SDPA) |
| torchtitan | `llama4/17bx128e` | 2/2 | — | — |
| torchtitan | `llama4/17bx16e` | 2/2 | full F/B (release grads) | — |
| torchtitan | `qwen3/0.6B` | 1/1 | full F/B | 2 AdamW deltas (SDPA); failed: AITER dtype |
| torchtitan | `qwen3/1.7B` | 1/1 | full F/B | 2 AdamW deltas (SDPA) |
| torchtitan | `qwen3/14B` | 1/1 | full F/B | DP shard 2: 2 measured updates |
| torchtitan | `qwen3/32B` | 1/1 | full F/B | DP shard 2: 2 measured updates |
| torchtitan | `qwen3/4B` | 1/1 | full F/B | DP shard 2: 2 measured updates |
| torchtitan | `qwen3/8B` | 1/1 | full F/B | DP shard 2: 2 measured updates |
| megatron | `qwen2.5_0.5B.yaml` | extra | full F/B | 2 Adam iterations |
| megatron | `qwen3_0.6B.yaml` | extra | full F/B | 2 Adam iterations |
| torchtitan | `qwen3/30B-A3B` | extra | full F/B; [one routed layer: EP1/EP2 expert gradients](../expert_parallel/README.md) | — |

**New semantic checks, separate from trainer-smoke coverage:** [Qwen3 and Llama-4 EP/TP clipping, DeepSeek-V2-Lite and Qwen3 packed attention, DeepSeek-V4 Flash MTP, Qwen3 cold resume](contracts.md). Full Qwen3-30B-A3B decoder depth was reached at TP2 for the norm audit; the full-depth fused scaling attempt did not complete an optimizer step.

**Native PyTorch FSDP2, separate from the TorchTitan trainer:** Llama 3.1-8B, DeepSeek-V3-16B, Qwen3 dense (0.6/1.7/4/8/14/32B) and Qwen3-30B-A3B each ran all layers and one sharded AdamW update on two MI355Xs, with an independent output-row gradient and update check. Only model definitions came from TorchTitan. See [the distributed records](distributed-mi355x.jsonl) and [probe scopes](README.md#distributed-llm-updates).

GLM-3.5 and MiMo are not bindings in this inventory. GLM-5 is a different model. Missing bindings and unmeasured rows are not proof that a family cannot train on one node.
