"""Check rank and batch divisibility in resolved Primus trainer recipes (no GPUs)."""

import argparse
import json
import subprocess
import sys
from pathlib import Path


def exact(n, d, axis):
    if n <= 0 or d <= 0 or n % d:
        raise ValueError(f"{axis}: {n} cannot be partitioned into positive groups of {d}")
    return n // d


def layout(world, tp, pp, cp, ep, etp, replicate, shard, local_batch, global_batch):
    if min(world, tp, pp, cp, ep, etp, replicate, local_batch) < 1:
        raise ValueError("world, rank-axis degrees and local batch must be positive")
    dp = exact(world, tp * pp * cp, "dense ranks")
    sharded = exact(dp, replicate, "DP replicas")
    if shard != -1 and shard != sharded:
        raise ValueError(f"configured DP shard {shard}, required {sharded}")
    # EP reuses physical ranks. It is not another divisor of the data batch degree.
    expert_replicas = exact(world, pp * replicate * ep * etp, "expert ranks")
    if global_batch == -1:
        global_batch = local_batch * dp
    steps = exact(global_batch, local_batch * dp, "global batch")
    return dict(dp=dp, expert_shard_groups=expert_replicas, accumulation=steps, global_batch=global_batch)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--primus", type=Path, required=True, help="trusted clean Primus checkout")
    cli.add_argument("--world", type=int, default=8)
    cli.add_argument("recipes", nargs="*", help="repo-relative files; default: all Megatron/TorchTitan MI355X recipes")
    args = cli.parse_args()
    root = args.primus.resolve()
    rev = subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", root, "status", "--porcelain", "--",
                                     "primus", "examples/megatron/configs", "examples/torchtitan/configs"])
    if dirty:
        cli.error("recipe or parser inputs differ from HEAD; use a clean source checkout")
    sys.path.insert(0, str(root))
    from primus.core.launcher.parser import PrimusParser

    recipes = [root / p for p in args.recipes] or sorted(
        p for backend in ("megatron", "torchtitan")
        for p in (root / "examples" / backend / "configs/MI355X").rglob("*.yaml"))
    if not recipes:
        cli.error("no recipe files found")
    failed = False
    for path in recipes:
        row = dict(primus=rev, recipe=str(path.relative_to(root)), world=args.world)
        try:
            parser = PrimusParser()
            parser.parse_exp(str(path))
            if not hasattr(parser.exp, "modules") and {"configs", "matchers"} <= vars(parser.exp).keys():
                print(json.dumps({**row, "status": "not_a_trainer", "reason": "precision rule file"}))
                continue
            module, = vars(parser.exp.modules)  # multi-module co-schedules are outside this contract
            parser.parse_trainer_module(module)  # real preset inheritance + environment defaults
            c = getattr(parser.exp.modules, module)
            if c.framework == "megatron":
                tp, pp = c.tensor_model_parallel_size, c.pipeline_model_parallel_size
                cp, ep = getattr(c, "context_parallel_size", 1), getattr(c, "expert_model_parallel_size", 1)
                etp = getattr(c, "expert_tensor_parallel_size", None)
                mbs, gbs, rep, shard = c.micro_batch_size, c.global_batch_size, 1, -1
                etp = tp if etp is None else etp
                row.update(model=c.model, per_token=c.calculate_per_token_loss)
            elif c.framework == "torchtitan":
                d = c.parallelism
                tp, pp, cp = d.tensor_parallel_degree, d.pipeline_parallel_degree, d.context_parallel_degree
                ep, etp = d.expert_parallel_degree, d.expert_tensor_parallel_degree
                rep, shard = d.data_parallel_replicate_degree, d.data_parallel_shard_degree
                mbs, gbs = c.training.local_batch_size, c.training.global_batch_size
                row.update(model=f"{c.model.name}/{c.model.flavor}")
            else:
                raise NotImplementedError(c.framework)
            row.update(tp=tp, pp=pp, cp=cp, ep=ep, etp=etp, dp_replicate=rep,
                       configured_dp_shard=shard, local_batch=mbs, configured_global_batch=gbs)
            try:
                if c.framework == "torchtitan" and ep > 1 and etp not in (1, tp):
                    raise ValueError("TorchTitan EP requires ETP=1 or ETP=TP")
                if c.framework == "megatron" and gbs <= 0:
                    raise ValueError("Megatron fixed global batch must be positive")
                fixed = -1 if c.framework == "torchtitan" and gbs < 0 else gbs
                row.update(layout(args.world, tp, pp, cp, ep, etp, rep, shard, mbs, fixed))
                row["status"] = "admissible"
            except ValueError as exc:
                row.update(status="incompatible", reason=str(exc))
        except (AttributeError, OSError, TypeError, ValueError, NotImplementedError) as exc:
            row.update(status="unresolved", reason=str(exc))
        print(json.dumps(row))
        failed |= row["status"] != "admissible"
    raise SystemExit(int(failed))
