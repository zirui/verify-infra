"""Replay pinned eager loss arithmetic on two DP ranks, without model weights."""

import argparse
import json
import os
import subprocess
from textwrap import dedent
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.nn.functional as F

PRIMUS = "462ae1552236ae7329d449e70c418ed8659e4a56"
TITAN = "73a0e6979dd10b6b1904098eb3c8f62c18ab87ce"


def source(repo, rev, path, first, last):
    """Compile exactly these reviewed lines from Git, never the dirty worktree."""
    spec = f"{rev}:{path}"
    text = subprocess.check_output(["git", "-C", repo, "show", spec], text=True)
    return compile(dedent("".join(text.splitlines(True)[first - 1:last])), spec, "exec")


def replay(args):
    # Loss implementations and their training-loop scaling, not copied formulas.
    ce = {"torch": torch}
    titan_loss = "torchtitan/components/loss.py"
    exec(source(args.titan, TITAN, titan_loss, 15, 15), ce)
    exec(source(args.titan, TITAN, titan_loss, 20, 27), ce)
    count = source(args.titan, TITAN, "torchtitan/train.py", 563, 563)
    scale_ce = source(args.titan, TITAN, "torchtitan/train.py", 538, 538)
    mse = source(args.primus, PRIMUS, "primus/backends/diffusion/models/flux/train_pipeline.py", 198, 198)
    scale_mse = source(args.primus, PRIMUS, "primus/backends/diffusion/trainers/base.py", 1117, 1117)

    rank = dist.get_rank()
    device = torch.device("cpu" if args.device == "cpu" else f"cuda:{int(os.environ['LOCAL_RANK'])}")
    labels = torch.tensor([[[2, 1, -100, -100], [-100] * 4],
                           [[4, 3, 0, 1], [1, -100, 4, 2]]], device=device)
    local = dict(local_valid_tokens=torch.zeros((), dtype=torch.int64, device=device),
                 IGNORE_INDEX=ce["IGNORE_INDEX"])
    for batch in labels[rank]:
        local["labels"] = batch
        exec(count, local)
    total = local["local_valid_tokens"]
    dist.all_reduce(total)
    results = []
    lengths = (2 if args.ragged else 4, 4)  # packed FLUX tokens per microbatch
    for case, width in (("token-sum", 5), ("element-mean", 64)):
        # Each coordinate is an independent shared parameter: a wrong weight
        # cannot disappear through cancellation in a single scalar gradient.
        data = torch.arange(2 * 2 * 4 * width, device=device).reshape(2, 2, 1, 4, width)
        p = ((data % 13 - 6).float() / 4).requires_grad_()
        targets = (data % 7 - 2).float()
        if case == "token-sum":
            logits = p.reshape(-1, width)[labels.flatten() != -100]
            ids = labels.flatten()[labels.flatten() != -100]
            ref = (logits.logsumexp(-1) - logits.gather(1, ids[:, None]).squeeze(1)).mean()
        else:
            squared = (p - targets).square()
            ref = torch.cat([squared[:, i, :, :n].flatten() for i, n in enumerate(lengths)]).mean()
        ref_grad, = torch.autograd.grad(ref, p)
        observed = torch.zeros((), device=device)
        for step in range(2):
            pred = p[rank, step]
            if case == "token-sum":
                loss_sum = ce["cross_entropy_loss"](pred, labels[rank, step][None])
                env = dict(loss_sum=loss_sum, global_valid_tokens=total)
                exec(scale_ce, env)
            else:
                n = lengths[step]
                env = dict(F=F, pred=pred[:, :n], target=targets[rank, step, :, :n])
                exec(mse, env)
                env.update(raw_loss=env["loss"], self=SimpleNamespace(grad_accum_steps=2))
                exec(scale_mse, env)
            env["loss"].backward()
            observed += env["loss"].detach()
        # Exercise the modeled DP SUM / MEAN explicitly; not FSDP internals.
        dist.all_reduce(observed)
        dist.all_reduce(p.grad)
        divisor = (2 if case == "element-mean" else 1) * (2 if args.extra_average else 1)
        observed /= divisor
        p.grad /= divisor
        passed = torch.isclose(observed, ref, rtol=1e-5, atol=1e-7) & torch.isclose(
            p.grad, ref_grad, rtol=1e-5, atol=1e-7).all()
        results.append(dict(contract=case, passed=bool(passed), loss=observed.item(),
                            reference=ref.item(), max_gradient_error=(p.grad - ref_grad).abs().max().item()))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primus", required=True, help="trusted Primus git clone")
    parser.add_argument("--titan", required=True, help="trusted TorchTitan git clone")
    parser.add_argument("--device", required=True, choices=["cpu", "rocm"])
    parser.add_argument("--extra-average", action="store_true")
    parser.add_argument("--ragged", action="store_true", help="use unequal latent block sizes")
    args = parser.parse_args()
    if int(os.environ.get("WORLD_SIZE", 0)) != 2:
        parser.error("launch with torchrun --nproc-per-node=2")
    if args.device == "rocm":
        if not torch.version.hip:
            parser.error("ROCm PyTorch required for --device rocm")
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl" if args.device == "rocm" else "gloo")
    try:
        checks = replay(args)
        if dist.get_rank() == 0:
            print(json.dumps(dict(torch=str(torch.__version__), hip=torch.version.hip,
                                  device=torch.cuda.get_device_name() if args.device == "rocm" else "cpu",
                                  ranks=dist.get_world_size(), backend=dist.get_backend(), ragged=args.ragged,
                                  primus=PRIMUS, titan=TITAN, extra_average=args.extra_average,
                                  checks=checks)), flush=True)
    finally:
        dist.destroy_process_group()
    raise SystemExit(int(not all(c["passed"] for c in checks)))
