"""Replay Megatron's standard GPT loss callback, schedule and dense DP gradient scaling."""

import argparse
import json
import os
from types import SimpleNamespace

import torch
import torch.distributed as dist

from replay import source

MEGATRON = "d3528a21301db2d12e92912b3ec025dc8a2ed4d6"


def check(repo, device, per_token, ragged):
    callback = source(repo, MEGATRON, "pretrain_gpt.py", 124, 129)
    schedule = source(repo, MEGATRON, "megatron/core/pipeline_parallel/schedules.py", 241, 245)
    finalize = source(repo, MEGATRON, "megatron/core/distributed/finalize_model_grads.py", 497, 501)
    rank = dist.get_rank()
    # Independent loss coordinates after the model's token CE; no logits or MoE aux loss here.
    p = torch.arange(16, dtype=torch.float32, device=device).reshape(2, 2, 4).requires_grad_()
    sizes = [[2, 0], [4, 3]] if ragged else [[2, 2], [2, 2]]
    mask = torch.arange(4, device=device) < torch.tensor(sizes, device=device).unsqueeze(-1)
    reference = p[mask].mean()
    grad, = torch.autograd.grad(reference, p)
    report = torch.zeros(2, device=device)
    tokens = torch.zeros((), dtype=torch.int, device=device)
    for batch in range(2):
        env = dict(torch=torch, loss_mask=mask[rank, batch], output_tensor=p[rank, batch])
        exec(callback, env)
        report += env["report"]["lm loss"]
        tokens += env["num_tokens"]
        env.update(output_tensor=env["loss"], num_microbatches=2,
                   config=SimpleNamespace(calculate_per_token_loss=per_token))
        exec(schedule, env)
        env["output_tensor"].backward()
    dist.all_reduce(report)
    dist.all_reduce(p.grad)
    if per_token:
        exec(finalize, dict(torch=torch, num_tokens=tokens, dp_cp_group=dist.group.WORLD,
                            model=[SimpleNamespace(scale_gradients=p.grad.mul_)]))
    else:
        p.grad /= dist.get_world_size()  # effective DDP AVG, CP=1; not a replay of DDP buckets
    mismatch = (~torch.isclose(p.grad, grad, rtol=1e-5, atol=1e-7)).nonzero()
    reported_loss = report[0] / report[1]
    result = dict(status="pass" if not len(mismatch) and torch.isclose(reported_loss, reference)
                  else "mismatch", per_token=per_token, counts=sizes, megatron=MEGATRON,
                  torch=str(torch.__version__), hip=torch.version.hip, backend=dist.get_backend(),
                  device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                  reported_global_token_mean=reported_loss.item(), reference=reference.item(),
                  max_gradient_error=(p.grad - grad).abs().max().item())
    if len(mismatch):
        index = tuple(mismatch[0].tolist())
        result.update(index=index, observed_weight=p.grad[index].item(), expected_weight=grad[index].item())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--megatron", required=True, help="clone containing the pinned gitlink")
    parser.add_argument("--device", required=True, choices=["cpu", "rocm"])
    parser.add_argument("--per-token", action="store_true", help="enable calculate_per_token_loss")
    parser.add_argument("--ragged", action="store_true", help="unequal valid counts, including an empty block")
    args = parser.parse_args()
    if int(os.environ.get("WORLD_SIZE", 0)) != 2:
        parser.error("launch with two ranks")
    device = torch.device("cpu")
    if args.device == "rocm":
        if not torch.version.hip:
            parser.error("ROCm PyTorch required")
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
    dist.init_process_group("gloo" if device.type == "cpu" else "nccl")
    try:
        result = check(args.megatron, device, args.per_token, args.ragged)
        if dist.get_rank() == 0:
            print(json.dumps(result), flush=True)
    finally:
        dist.destroy_process_group()
    raise SystemExit(int(result["status"] != "pass"))
