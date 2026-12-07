"""Exact bounded check of the weight of each loss element in a DP update."""

import argparse
import itertools
import json
from fractions import Fraction


def check(contract, extra_average=False, ragged=False):
    checked = 0
    for ranks, steps in itertools.product((1, 2), repeat=2):
        for counts in itertools.product(range(4), repeat=ranks * steps):
            total = sum(counts)
            if not total:
                continue
            if contract == "element-mean" and (0 in counts or (not ragged and len(set(counts)) != 1)):
                continue
            # Unit basis: give one element a unit loss (or unit derivative),
            # all others zero. Elements inside a block have identical weight.
            for block, count in enumerate(counts):
                if not count:
                    continue
                block_sums = [Fraction(int(i == block)) for i in range(len(counts))]
                rank_sums = [sum(counts[i:i + steps]) for i in range(0, len(counts), steps)]
                if contract == "token-sum":
                    contributions = [s / sum(rank_sums) for s in block_sums]
                else:  # each local mean is normalized again by the accumulation window
                    contributions = [s / n / steps for s, n in zip(block_sums, counts)]
                partials = [sum(contributions[i:i + steps]) for i in range(0, len(counts), steps)]
                weight = sum(partials) if contract == "token-sum" else sum(partials) / ranks
                if extra_average:
                    weight /= ranks
                expected = Fraction(1, total)
                if weight != expected:
                    return {"status": "counterexample", "contract": contract, "ranks": ranks,
                            "steps": steps, "counts": counts, "block": block,
                            "expected": str(expected), "observed": str(weight)}
                checked += 1
    return {"status": "bounded_pass", "contract": contract, "basis_checks": checked}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extra-average", action="store_true", help="inject a second DP division")
    parser.add_argument("--ragged", action="store_true", help="relax the equal-size FLUX precondition")
    args = parser.parse_args()
    results = [check(case, args.extra_average, args.ragged) for case in ("token-sum", "element-mean")]
    print(json.dumps(results))
    raise SystemExit(int(any(r["status"] != "bounded_pass" for r in results)))
