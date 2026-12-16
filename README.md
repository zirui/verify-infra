# verify-infra

Small, executable correctness contracts for training and inference infrastructure. Cases check what a run promises about **targets, attention, expert routing, gradients, parameter updates, and parallel layouts**. An algebraic proof applies to its formula; a tensor or trainer check applies to the code path and inputs it actually ran.

| Question | Evidence |
|---|---|
| [Which token does SFT supervise?](target_mask/README.md) | A real non-packed Primus path selects padding instead of the answer; the packed control selects the answer. |
| [Does a shared RoPE rotation preserve the Q/K dot product?](rotary/README.md) | An exact-real proof, a DeepSeek classic-attention counterexample and a passing dtype repair control. |
| [Does expert parallelism preserve a routed MoE layer?](expert_parallel/README.md) | On two MI355Xs, trace token IDs to each expert and compare outputs and W1/W2/W3 gradients against EP1 and an independent reference, including an empty owner. A [token-local gradient check](expert_parallel/README.md#does-a-gradient-return-to-its-source-token) also runs on real Megatron and TorchTitan EP2 layers. Separate trainer probes expose a DeepSeek FP32 combine and an uninitialized GPT-OSS router bias. |
| [Does partitioning change an update?](loss_normalization/README.md) | Exact-real proofs, finite rational checks and distributed replays; a [two-rank native FSDP2 experiment](loss_normalization/README.md#one-real-fsdp2-update) checks reduced gradients **and** AdamW parameter deltas against an unsplit objective. |
| [Does the loss contract survive a model forward and backward?](model_smoke/README.md) | [Distributed LLM updates](model_smoke/README.md#distributed-llm-updates) distinguish real trainer steps from a numerical update oracle. On eight MI355Xs the Qwen3.5-35B output-row update exposes a block-mean/global-token mismatch. The [coverage table](model_smoke/coverage.md) distinguishes full-depth gradient checks, smaller proxies, optimizer runs and unmeasured configurations. |
| [Does an optimization preserve training semantics?](model_smoke/contracts.md) | Real EP/TP gradient clipping, packed attention isolation, MTP shared-head gradients and cold checkpoint resume. Includes a TP clipping counterexample after a full-depth Qwen3 backward. A separate [CPU cache check](target_mask/README.md#a-cache-hit-must-reproduce-todays-packs) tests warm vs fresh SFT packs. |
| [Does moving a collective wait change the consumer's data?](single_node/README.md#does-moving-the-all-gather-wait-change-wgrad) | Megatron TP2 backward: check source/round tags at the wgrad consumer, and distinguish device-traced gather/GEMM overlap from a merely asynchronous launch. |
| [Can a recipe tile eight ranks?](single_node/README.md) | 140 Primus presets classified; 116 admissible layouts checked against the backend constructors. Not a memory or execution guarantee. |

**[Findings](FINDINGS.md)** separates wrong results, objective-dependent mismatches, and failures to run on ROCm. For a CPU-only example, run `python3 loss_normalization/model.py`; add `--extra-average` to obtain an intentional counterexample (exit 1).

## Generic evidence, case-specific verdicts

The shared [tensor comparison](tensor_check.py) answers one question: for two nonempty, same-shaped float tensors, how many elements violate `abs(actual - reference) <= atol + rtol * abs(reference)`, and what is the maximum absolute error? It computes in FP64 on the input device, fails nonfinite errors (no meaningful finite maximum), and rejects malformed comparisons rather than broadcasting or declaring an empty check a pass. Use it on bounded observations; it materializes FP64 temporaries. Compare discrete IDs exactly instead.

The case still owns reference execution, state/input replay, what to observe, and tolerances. The existing [FSDP2 check](loss_normalization/fsdp_step.py) uses the same comparator for reduced gradients and AdamW deltas, with different budgets. Route ownership, exact checkpoint hashes, and algebraic proofs keep their own verdicts. There is no universal score, seed reset, or model runner. For a stochastic path, first measure repeated references from equivalent starting states; this comparator alone is not a distribution test.

**Formal review.** Keep proof premises and obligations beside the property, not in the tensor comparator. For the SMT-LIB cases, Z3 exiting 0 only means it executed the commands: both `sat` and `unsat` can be the *expected* answer. [`test_proofs.py`](test_proofs.py) checks the decision sequence for rotation, dispatch and clipping; flipping the rotation's minus to plus changes the invariance query from `unsat` to `sat` and fails the test. The Python [loss proof](loss_normalization/prove.py) already checks premise satisfiability and the negated theorem. Neither proves the floating-point implementation or a training trajectory.

```bash
uv run --with z3-solver==4.15.4.0 python -m unittest test_proofs
uv run loss_normalization/prove.py
```

### CPU replay: one model, two contracts

[`gpt2_replay.py`](model_smoke/gpt2_replay.py) runs a randomly initialized two-layer GPT-2, dropout off, no downloads. In inference, compare every next-token logit in four cached decode steps against uncached FP64 full-prefix recomputation on the same token history. In training, compare every parameter gradient and first AdamW delta after two FP32 microbatches against one unsplit FP64 batch from the same weights. Equal batch lengths and non-negligible Adam epsilon matter. These are differential and partition-invariance checks on the same model code, not independent proofs of GPT-2, sampling quality, or multi-step convergence.

From the repo root (tested with PyTorch 2.4.0 and Transformers 4.52.4):

```bash
python3 -m unittest test_tensor_check
python3 -m model_smoke.gpt2_replay inference          # exit 0
python3 -m model_smoke.gpt2_replay inference --fault  # drop prefix: exit 1
python3 -m model_smoke.gpt2_replay training           # exit 0
python3 -m model_smoke.gpt2_replay training --fault   # extra average: exit 1
```

| CPU observation | Clean: mismatches / elements | Fault: mismatches / elements |
|---|---:|---:|
| Decode logits | 0 / 256 | 256 / 256 |
| Gradients | 0 / 7360 | 7049 / 7360 |
| Update deltas | 0 / 7360 | 7049 / 7360 |

Each invocation emits per-observation JSON before its numerical exit. A process error without a complete record is not a detected fault. **Inference verification beyond this cached-decode smoke is TODO**; there is no serving, sampling or quality profile yet.

### Training dynamics consistency

The contract is a *trajectory*, not a final loss: give both arms identical initial weights, fresh optimizer state and the same ordered batches. Let each arm advance its own weights and moments; copying the reference back between steps would hide drift. Compare pre-update loss, gradients and their global norm; then compare each update delta, resulting weight, both Adam moments and exact step counters. Keep the first differing step **and** the metric: a backward fault and an optimizer fault can have the same scalar loss.

The reusable [AdamW observation function](model_smoke/training_dynamics.py) takes a model and an existing optimizer after backward, executes one real step and returns named tensors for **immediate** comparison. It assumes small dense unsharded models, active gradients and ordinary AdamW without AMSGrad. It does not own the training loop, data, optimizer setup or tolerances. For a sharded trainer, observe at the real reduction/step boundary as in the FSDP2 case; do not treat a local shard norm as a global norm.

The GPT-2 binding fixes seed 23, dropout off, single CPU thread, precomputed batches and constant LR. It compares FP32 microbatch accumulation to an unsplit FP64 forward with explicit shifted-label CE, over 28 named parameters (7,360 elements). `--steps` defaults to one. From the repo root:

```bash
python3 -m model_smoke.gpt2_replay training --steps 4                 # exit 0
python3 -m model_smoke.gpt2_replay training --steps 4 --fault         # extra average: exit 1
python3 -m model_smoke.gpt2_replay training --steps 4 --reset-moment  # exit 1
python3 -m unittest model_smoke.test_training_dynamics
```

| Four consecutive CPU updates | First difference | Later evidence |
|---|---|---|
| Clean | None; all named checks pass | Fresh-process replay produced identical four-step reports |
| Extra gradient division | Step 1: loss passes, 7,049 gradient and 7,049 delta elements fail | Step 2 loss differs |
| Clear only first moments before update 2 | Step 1 passes. Step 2 loss, gradients, second moments and counters pass; 7,106 first-moment and 7,043 delta elements fail | Step 3 loss differs: 3.434071 vs 3.439730 |

Budgets are explicit per observable in the binding. This tests finite-horizon update consistency under a partition change, not independent correctness of the shared AdamW implementation, long-run convergence, or stochastic/distributed reproducibility.

## Extending a case

Reuse the **property and independent reference**, not a verdict about another backend. For a new implementation, bind its actual operations at a pinned revision and check a passing control and a case that should fail. Use a separate case when the property changes: a passing loss oracle on the same logits cannot detect an incorrect attention layer.

**Transferring an optimization.** Freeze the source revision, patch, target workload and tolerances before testing the candidate there. Replay stock and patched code with identical inputs. Record separately (1) whether the claimed path ran on the expected ranks, (2) whether its outputs and gradients meet an independent reference, and (3) which resource was actually measured. Missing observations or an untested topology are coverage gaps, not passes. The [BF16 combine replay](expert_parallel/README.md#transfer-check-one-patch-two-independent-verdicts) demonstrates both a numerically valid wrong dtype and a correct dtype with wrong gradients.

There is no common trainer base class or scheduler here. A small backend-specific probe is easier to audit than an adapter that hides whether gradient reduction was simulated or executed. The cost is explicit: review each binding when upstream changes, and record which components are fixtures. For an external task judge such as [Evox](https://github.com/zirui/evox), pin the specification, oracle and source revisions outside the candidate's writable paths.
