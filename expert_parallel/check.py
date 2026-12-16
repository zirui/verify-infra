"""Compare a routed SwiGLU layer on a global batch and two contiguous expert shards."""
import argparse
import copy
import json
import os
from contextlib import nullcontext
from functools import partial

from combine_witness import ObserveMultiply

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Shard
from torch.distributed.tensor.parallel import parallelize_module
from torchtitan.distributed.expert_parallel import ExpertParallel
from torchtitan.models.moe import moe
from torchtitan.protocols.train_spec import get_train_spec

cli = argparse.ArgumentParser(description=__doc__)
cli.add_argument('family', choices=['qwen3', 'deepseek_v3'])
cli.add_argument('--kernel', choices=['loop', 'turbo'], default='loop')
cli.add_argument('--traffic', choices=['mixed', 'empty', 'all'], default='mixed')
cli.add_argument('--fault', choices=['rotate-return', 'halve-w1-grad'], help='negative control on EP2 only')
cli.add_argument('--check-combine', action='store_true', help='require a BF16 EP2 weighted multiply on every rank')
a = cli.parse_args()
if a.check_combine and (a.family, a.kernel) != ('deepseek_v3', 'turbo'):
    cli.error('--check-combine requires deepseek_v3 --kernel turbo')
rank = int(os.environ['LOCAL_RANK'])
torch.cuda.set_device(rank)
dist.init_process_group('nccl')
assert dist.get_world_size() == 2
mesh = init_device_mesh('cuda', (2,), mesh_dim_names=('ep',))
flavor = {'qwen3': '30B-A3B', 'deepseek_v3': '16B'}[a.family]
model = get_train_spec(a.family).model_args[flavor]
cfg = copy.copy(model.moe_args)
cfg.num_shared_experts = 0  # isolate the routed branch
cfg.use_grouped_mm = a.kernel == 'turbo'
assert cfg.score_func == 'softmax' and not cfg.score_before_experts and cfg.num_expert_groups is None
if cfg.use_grouped_mm:
    from primus.backends.torchtitan.models.moe.moe import _run_experts_grouped_mm
    moe._run_experts_grouped_mm = partial(_run_experts_grouped_mm, use_fp8=False)
    if a.family == 'deepseek_v3':
        from primus.backends.torchtitan.patches.dsv3_v022_perf_patches import _moe_forward_bf16_combine
        moe.MoE.forward = _moe_forward_bf16_combine

torch.manual_seed(81)
e, k, d = cfg.num_experts, cfg.top_k, model.dim
tiles = (e+k-1)//k
split, tail = {'mixed': (5, 7), 'empty': (129, 7), 'all': (tiles+1, tiles+3)}[a.traffic]
n_tokens = split + tail
with torch.device('cuda'), torch.no_grad():
    layer = moe.MoE(cfg, d, model.moe_inter_dim).bfloat16()
    layer.init_weights(.02, torch.device('cuda'))
    x = torch.randn(n_tokens, d).bfloat16()
    dy = torch.randn_like(x)
    tid, slot = torch.arange(n_tokens), torch.arange(k)
    # One-hot features prescribe distinct gate logits. Column zero tags real tokens; pads are zero.
    x[:, 0] = tid + 1
    x[:, 1:n_tokens+1] = torch.eye(n_tokens)
    start = (tid % 4 != 0) * (e//2) + tid % 2
    if a.traffic == 'empty':
        start = e//2 + tid % 2
    elif a.traffic == 'all':
        start = ((tid % tiles)*k).clamp_max(e-k)
    ids = start[:, None] + slot
    logits = torch.full((n_tokens, e), -4.).scatter(1, ids, (2. - slot/8).expand(n_tokens, -1))
    layer.router.gate.weight.zero_()
    layer.router.gate.weight[:, 1:n_tokens+1] = logits.T
    scores = logits.double().softmax(1).gather(1, ids)
    if cfg.route_norm:
        scores /= scores.sum(1, keepdim=True)
    scores *= cfg.route_scale

# Direct sparse formula: no backend sorting, padding, collectives or grouped GEMM.
# Only active experts need reference matrices; an idle expert must have exactly zero gradient.
ref_y = torch.zeros_like(x, dtype=torch.float32)
ref_dw = {}
for expert in ids.unique().tolist():
    t, j = torch.where(ids == expert)
    w1, w2, w3 = [p[expert].detach().float().requires_grad_() for p in layer.experts.parameters()]
    h = x[t].float()
    y = ((F.silu(h @ w1.T) * (h @ w3.T)) @ w2.T) * scores[t, j, None].float()
    ref_y.index_add_(0, t, y.detach())
    ref_dw[expert] = torch.autograd.grad((y * dy[t]).sum(), (w1, w2, w3))


def discrepancy(actual, expected):
    a32, b32 = actual.detach().float(), expected.detach().float()
    err = (a32-b32).norm()/b32.norm().clamp_min(1e-30)
    return err.item() if torch.isfinite(err) else float('inf')


# Same weights throughout. EP1 sees all tokens; EP2 splits both the tokens and the expert axis.
report = {}
for degree in (1, 2):
    local = slice(None) if degree == 1 else (slice(0, split) if rank == 0 else slice(split, None))
    first = 0 if degree == 1 else rank * (e//2)
    if degree == 2:
        parallelize_module(layer.experts, mesh, ExpertParallel())
        assert layer.experts.w1.placements == (Shard(0),)
    layer.zero_grad(set_to_none=True)
    routes, received = [], []
    rh = layer.router.register_forward_hook(lambda _, args, out: routes.append(out))
    dh = layer.experts.register_forward_pre_hook(lambda _, args: received.append(args))
    if degree == 2 and a.fault == 'rotate-return':
        layer.experts.register_forward_hook(lambda _, args, out: out.roll(1, 0))
    if degree == 2 and a.fault == 'halve-w1-grad':
        layer.experts.w1.register_hook(lambda g: g * .5)
    observe = degree == 2 and a.check_combine
    with ObserveMultiply() if observe else nullcontext() as witness:
        out = layer(x[local][None])[0]
    if observe:
        products = [None, None]
        dist.all_gather_object(products, witness.products)
        report['ep2_products'] = products
        report['product_matches'] = all(len(rows) == 1 and rows[0]['shape'] == [n, k, d] and
            rows[0]['routed'] == rows[0]['scores'] == rows[0]['product'] == 'torch.bfloat16'
            for rows, n in zip(products, (split, tail)))
    (out.float()*dy[local]).sum().backward()
    rh.remove()
    dh.remove()
    (weight, selected, counts), = routes
    indices = selected.argsort(1)
    route_ok = torch.equal(selected.gather(1, indices), ids[local]) and torch.equal(
        counts.long(), ids[local].flatten().bincount(minlength=e))
    score_error = (weight.gather(1, indices)-scores[local]).abs().max().item()
    (rows, sizes), = received
    offset = 0
    dispatch_ok = len(sizes) == e//degree
    for n, size in enumerate(sizes.tolist()):
        tags = rows[offset:offset+size, 0].detach()
        expected_tags = torch.where(ids == first+n)[0]+1
        dispatch_ok &= torch.equal(tags[tags != 0].sort().values, expected_tags)
        offset += size
    dispatch_ok &= not bool(rows[offset:, 0].count_nonzero())
    grad_errors = []
    for wi, p in enumerate(layer.experts.parameters()):
        g = p.grad if degree == 1 else p.grad.to_local()
        assert len(g) == e//degree
        for n, actual in enumerate(g):
            ref = ref_dw.get(first+n)
            grad_errors.append(discrepancy(actual, ref[wi]) if ref else float(bool(actual.count_nonzero())))
    # max across ranks so the idle rank or a nonzero exit cannot mask the other rank's verdict
    errors = torch.tensor([not route_ok, score_error, not dispatch_ok, discrepancy(out, ref_y[local]),
                           max(grad_errors)], device='cuda')
    dist.all_reduce(errors, op=dist.ReduceOp.MAX)
    report[f'ep{degree}'] = dict(zip(('wrong_routes','score_max_abs','wrong_dispatch','output_rel_l2','expert_grad_max_rel_l2'), errors.tolist()))
    if degree == 1:
        full_y = out.detach()
        full_dw = [p.grad.detach().chunk(2)[rank].clone() for p in layer.experts.parameters()]
    else:
        pair = torch.tensor([discrepancy(out, full_y[local]), max(discrepancy(g, r) for p, gold in zip(layer.experts.parameters(), full_dw)
                            for g, r in zip(p.grad.to_local(), gold))], device='cuda')
        dist.all_reduce(pair, op=dist.ReduceOp.MAX)
        report['partition_output_rel_l2'], report['partition_grad_max_rel_l2'] = pair.tolist()

passed = all(not m['wrong_routes'] and not m['wrong_dispatch'] and m['score_max_abs'] < 1e-6 and
             max(m['output_rel_l2'], m['expert_grad_max_rel_l2']) < .025 for m in (report['ep1'],report['ep2'])) and max(pair.tolist()) < .025
if a.check_combine:
    report['semantics_passed'] = passed
    passed = passed and report['product_matches']
if rank == 0:
    print('MOE_RESULT', json.dumps(dict(family=a.family, flavor=flavor, experts=e, top_k=k, dim=d, hidden=model.moe_inter_dim,
          kernel=a.kernel, traffic=a.traffic, fault=a.fault,
          sends=[(part.flatten()//(e//2)).bincount(minlength=2).tolist() for part in ids.split([split, tail])],
          active_experts=len(ref_dw), device=torch.cuda.get_device_name(),
          input_dtype=str(x.dtype), output_dtype=str(out.dtype), passed=passed,
          torch=str(torch.__version__), hip=torch.version.hip, **report)), flush=True)
dist.destroy_process_group()
raise SystemExit(int(not passed))
