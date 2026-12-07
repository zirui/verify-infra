# /// script
# dependencies = ["z3-solver==4.15.4.0"]
# ///
"""Exact-real obligations for arbitrary positive counts. Run: uv run prove.py"""

import json

import z3

n, m, a, b = z3.Reals("n m a b")  # two nonempty blocks: counts and sums
ranks, steps, total = z3.Reals("ranks steps total")

local_average = (a / n + b / m) / 2
global_average = (a + b) / (n + m)
obligations = {
    # A scalar check can accidentally agree even with the wrong weighting.
    "two_block_loss_agreement": (z3.And(n > 0, m > 0),
                                  (local_average == global_average) == z3.Or(n == m, a * m == b * n)),
    # Test the derivative for an arbitrary *valid* tagged loss element.
    "microbatch_gradient_agreement": (z3.And(n > 0, ranks > 0, steps > 0, total >= n),
                                       (1 / n / steps / ranks == 1 / total) == (n * steps * ranks == total)),
    # Summing first and scaling the accumulated gradient is equivalent to
    # scaling every contribution by the SAME global count before backward.
    "pre_vs_post_global_division": (total > 0, a / total + b / total == (a + b) / total),
}

if __name__ == "__main__":
    for name, (premise, theorem) in obligations.items():
        solver = z3.SolverFor("QF_NRA")
        solver.add(premise)
        if solver.check() != z3.sat:
            raise SystemExit(f"{name}: unsatisfied premises")
        solver.add(z3.Not(theorem))
        decision = solver.check()
        print(json.dumps({"obligation": name, "negation": str(decision), "z3": z3.get_version_string()}))
        if decision != z3.unsat:
            raise SystemExit(str(solver.model()) if decision == z3.sat else solver.reason_unknown())
