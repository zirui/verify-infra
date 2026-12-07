"""Replay admitted layouts using backend rank constructors. No training or communication."""

import argparse
import json
import subprocess
from pathlib import Path

import torch


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("backend", choices=("megatron", "torchtitan"))
    cli.add_argument("inventory", type=Path)
    args = cli.parse_args()
    inventory = map(json.loads, args.inventory.read_text().splitlines())
    rows = [r for r in inventory if r["status"] == "admissible" and r["recipe"].split("/")[1] == args.backend]
    if not rows or len({r["world"] for r in rows}) != 1 or not __debug__:
        cli.error("need admitted recipes from one world size and Python assertions enabled")
    world = rows[0]["world"]
    if args.backend == "megatron":
        from megatron.core import parallel_state
        from megatron.core.num_microbatches_calculator import ConstantNumMicroBatchesCalculator
        from megatron.core.parallel_state import RankGenerator
        module = parallel_state
    else:
        import torch.distributed as dist
        from torch.testing._internal.distributed.fake_pg import FakeStore
        import torchtitan.distributed.parallel_dims as titan

        titan.device_type = "cpu"
        dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=world)
        module = titan

    package = Path(module.__file__).resolve().parent
    revision = subprocess.check_output(["git", "-C", package, "rev-parse", "HEAD"], text=True).strip()
    for r in rows:
        tp, pp, cp, ep, etp = (r[key] for key in ("tp", "pp", "cp", "ep", "etp"))
        if args.backend == "megatron":
            order = "tp-cp-ep-dp-pp"  # default ordering used by these recipes
            dense = RankGenerator(tp, 1, r["dp"], pp, cp, order)
            expert = RankGenerator(etp, ep, r["expert_shard_groups"], pp, 1, order)
            for grid in (dense, expert):
                for axis in ("tp", "pp", "dp", "ep", "cp"):
                    groups = grid.get_ranks(axis)
                    assert sorted(i for group in groups for i in group) == list(range(world)), r["recipe"]
            assert dense.get_ranks("pp") == expert.get_ranks("pp"), r["recipe"]
            batch = ConstantNumMicroBatchesCalculator(r["configured_global_batch"], r["local_batch"], r["dp"], False, 0)
            assert batch.get() == r["accumulation"], r["recipe"]
        else:
            dims = titan.ParallelDims(r["dp_replicate"], r["configured_dp_shard"], cp, tp, pp, ep, etp, world)
            dims.build_mesh()  # calls TorchTitan's own per-axis mesh validation
            assert dims._meshes["batch"].size() == r["dp"], r["recipe"]
            assert dims._meshes["efsdp"].size() == r["expert_shard_groups"], r["recipe"]
            local = r["local_batch"] * dims._meshes["batch"].size()
            configured = r["configured_global_batch"]
            assert r["accumulation"] * local == (local if configured < 0 else configured), r["recipe"]
    if args.backend == "torchtitan":
        dist.destroy_process_group()
    print(json.dumps(dict(backend=args.backend, revision=revision, world=world, admitted_witnesses=len(rows),
                          status="pass", torch=str(torch.__version__))))
