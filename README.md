# verify-infra

Small, executable correctness contracts for AI infrastructure. Each case owns
its specification, source bindings, oracle and evidence. There is no agent
runtime or scheduler.

| Question | Strongest evidence in this repository |
|---|---|
| [Does the SFT mask supervise the next token?](target_mask/README.md) | Actual Primus counterexample: non-packed DeepSeek V2 Lite SFT can select padding instead of the answer. Packed control passes on the same input. |
| [Does rotary position encoding preserve a same-position dot product?](rotary/README.md) | In Primus's TorchTitan DeepSeek classic attention, a cast discards the sine component. A unit query/key pair gives `0.29059` instead of `1`. |
| [Does the loss contract survive a real model forward/backward?](model_smoke/README.md) | MI355X gradient checks include Qwen, DeepSeek Lite, all 43 V4 Flash decoder layers, Llama, Mixtral and GPT-OSS. The [coverage table](model_smoke/coverage.md) separates these from optimizer runs, including FLUX 535M, and unsuccessful attempts. |
| [Is one update invariant under partitioning?](loss_normalization/README.md) | Three unbounded exact-real Z3 obligations, finite rational checks, and pinned distributed tensor replays. In Megatron, a correct reported token mean can hide incorrect gradient weights for a global-token-mean objective. |
| [Can a preset tile eight ranks?](single_node/README.md) | All 140 Primus Megatron/TorchTitan MI355X example trainer YAMLs classified (129 LLM, 11 diffusion). 116 integer witnesses also checked with backend rank constructors. This is not a GPU execution count. |

## Loss normalization

Splitting one update across data-parallel ranks and accumulation steps must give
each valid loss element the same weight as in an unsplit batch. A training run
can have finite loss and still violate this property.

| Primus MI355X recipe | Production arithmetic exercised |
|---|---|
| [Llama 3.1 8B BF16](https://github.com/AMD-AGI/Primus/blob/462ae1552236ae7329d449e70c418ed8659e4a56/examples/torchtitan/configs/MI355X/llama3.1_8B-BF16-pretrain.yaml) | TorchTitan masked token CE sum / global valid-token count |
| [GPT-OSS 20B BF16](https://github.com/AMD-AGI/Primus/blob/462ae1552236ae7329d449e70c418ed8659e4a56/examples/torchtitan/configs/MI355X/gpt_oss_20B-BF16-pretrain.yaml) | Same TorchTitan loss and non-pipeline trainer, not a second independent implementation |
| [DeepSeek V2 Lite BF16](https://github.com/AMD-AGI/Primus/blob/462ae1552236ae7329d449e70c418ed8659e4a56/examples/megatron/configs/MI355X/deepseek_v2_lite-BF16-pretrain.yaml) | Standard Megatron GPT masked loss, schedule and dense-gradient normalization at CP=1; not expert/auxiliary gradient reduction |
| [FLUX.1-dev](https://github.com/AMD-AGI/Primus/blob/462ae1552236ae7329d449e70c418ed8659e4a56/examples/diffusion/configs/MI355X/flux.1_dev_t2i-pretrain.yaml) | Primus diffusion MSE over packed latent elements / accumulation steps |

```bash
python3 loss_normalization/model.py
python3 loss_normalization/model.py --extra-average  # should emit witnesses and exit 1
```

See the [case](loss_normalization/README.md) for the precise bounds, source
anchors, distributed replay commands and results. These are checks at the loss
boundary, not qualifications of the full models or training configurations.

## Using or extending a case

Following [vstack](https://haoailab.com/blogs/verifiable-llm-infra/), state the
observable property and its assumptions first. Pin the implementation and map
the modeled operations to source. Run a passing control and a mutation that must
fail. Distinguish model counterexamples, implementation mismatches and tool
failures; a missing GPU or source checkout says nothing about correctness.

To extend coverage, add a sibling directory for a different property, or add a
source binding and replay to an existing property. An agent can propose changes;
an [Evox](https://github.com/zirui/evox) task judge should pin its accepted spec,
oracle and case revision outside the candidate's writable paths. Use the
expected reports as task-local checks, not as the performance score. The initial
replay checks frozen source revisions, not arbitrary candidate worktrees.
