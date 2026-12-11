# verify-infra

Small, executable correctness contracts for training infrastructure. Cases check what a run promises about **targets, attention, expert routing, gradients, parameter updates, and parallel layouts**. An algebraic proof applies to its formula; a tensor or trainer check applies to the code path and inputs it actually ran.

| Question | Evidence |
|---|---|
| [Which token does SFT supervise?](target_mask/README.md) | A real non-packed Primus path selects padding instead of the answer; the packed control selects the answer. |
| [Does a shared RoPE rotation preserve the Q/K dot product?](rotary/README.md) | An exact-real proof, a DeepSeek classic-attention counterexample and a passing dtype repair control. |
| [Does expert parallelism preserve a routed MoE layer?](expert_parallel/README.md) | On two MI355Xs, trace token IDs to each expert and compare outputs and W1/W2/W3 gradients against EP1 and an independent reference, including an empty owner. A [token-local gradient check](expert_parallel/README.md#does-a-gradient-return-to-its-source-token) also runs on real Megatron and TorchTitan EP2 layers. Separate trainer probes expose a DeepSeek FP32 combine and an uninitialized GPT-OSS router bias. |
| [Does partitioning change an update?](loss_normalization/README.md) | Exact-real proofs, finite rational checks and distributed replays; a [two-rank native FSDP2 experiment](loss_normalization/README.md#one-real-fsdp2-update) checks reduced gradients **and** AdamW parameter deltas against an unsplit objective. |
| [Does the loss contract survive a model forward and backward?](model_smoke/README.md) | [Distributed LLM updates](model_smoke/README.md#distributed-llm-updates) distinguish real trainer steps from a numerical update oracle. On eight MI355Xs the Qwen3.5-35B output-row update exposes a block-mean/global-token mismatch. The [coverage table](model_smoke/coverage.md) distinguishes full-depth gradient checks, smaller proxies, optimizer runs and unmeasured configurations. |
| [Does an optimization preserve training semantics?](model_smoke/contracts.md) | Real EP/TP gradient clipping, packed attention isolation, MTP shared-head gradients and cold checkpoint resume. Includes a TP clipping counterexample after a full-depth Qwen3 backward. A separate [CPU cache check](target_mask/README.md#a-cache-hit-must-reproduce-todays-packs) tests warm vs fresh SFT packs. |
| [Can a recipe tile eight ranks?](single_node/README.md) | 140 Primus presets classified; 116 admissible layouts checked against the backend constructors. Not a memory or execution guarantee. |

**[Findings](FINDINGS.md)** separates wrong results, objective-dependent mismatches, and failures to run on ROCm. For a CPU-only example, run `python3 loss_normalization/model.py`; add `--extra-average` to obtain an intentional counterexample (exit 1).

## Extending a case

Reuse the **property and independent reference**, not a verdict about another backend. For a new implementation, bind its actual operations at a pinned revision and check a passing control and a case that should fail. Use a separate case when the property changes: a passing loss oracle on the same logits cannot detect an incorrect attention layer.

There is no common trainer base class or scheduler here. A small backend-specific probe is easier to audit than an adapter that hides whether gradient reduction was simulated or executed. The cost is explicit: review each binding when upstream changes, and record which components are fixtures. For an external task judge such as [Evox](https://github.com/zirui/evox), pin the specification, oracle and source revisions outside the candidate's writable paths.
