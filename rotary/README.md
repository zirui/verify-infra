# Does a rotary position embedding preserve a same-position dot product?

For queries and keys rotated by the same orthogonal matrix `R`,
`(Rq)·(Rk) = q·k`. With identity projections and `q=k=(1,0,0,0)`,
the first rotary pair at position 1 is `(cos(1), sin(1))`. BF16 rounding
can perturb the result slightly; it cannot erase the sine.

[`dot.smt2`](dot.smt2) proves this for arbitrary exact-real query/key pairs
and any `(c,s)` on the unit circle. It also proves that discarding `s` preserves
the dot **if and only if** `s=0` or the original dot was zero. This explains
why a position-zero control alone misses the bug. Run
`uvx --from z3-solver==4.15.4.0 z3 rotary/dot.smt2` from the repository root;
expect `sat, unsat, unsat` (feasible premise, neither theorem has a counterexample).
This algebraic proof does not model BF16 arithmetic or prove the backend code.

[`check.py`](check.py) calls Primus's real TorchTitan DeepSeek classic
`MultiHeadAttention.forward`, reduced to one four-dimensional head. It taps
the actual Q/K passed to the inner attention; it does not replace the RoPE
or use the model's own rotation to compute the oracle. Position 0 is the
identity control. The position-1 independent scalar reference is FP64
`math.cos/sin`, converted to FP32 for comparison; absolute tolerances are
`0.005` per coordinate and `0.01` for the dot product.

At [the pinned Primus cast](https://github.com/AMD-AGI/Primus/blob/462ae1552236ae7329d449e70c418ed8659e4a56/primus/backends/torchtitan/models/deepseek_v3/model/model.py#L121-L126)
the complex frequency table is moved to the real activation dtype. The
observed query pair was `(0.5390625, 0)` and `q·k = 0.29058837890625`,
not 1. This is a functional counterexample **before attention**, not just a
warning. It applies to Primus's classic attention option, not all TorchTitan
DeepSeek implementations. A loss-normalization pass on those logits says
nothing about rotation or downstream training quality.

The [paired observations](observations.jsonl) include a repair control: on an
isolated copy, moving the frequency table to `x.device` **without converting
its dtype** gave `(0.5390625, 0.83984375)` and dot product `0.995926`. The
same checker then passed both positions. No change was made to upstream.

From a writable scratch directory with Primus and its pinned TorchTitan on
`PYTHONPATH`, run `python /path/to/verify-infra/rotary/check.py` in the same
Primus image as the model checks; no GPU devices are needed. The unmodified
implementation should report `pass, mismatch` and exit 1. A failure to import
the backend is not a counterexample.
