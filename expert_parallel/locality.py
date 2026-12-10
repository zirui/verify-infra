"""A token-local MoE has a block-diagonal input Jacobian, even across expert shards."""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist

cli = argparse.ArgumentParser(description=__doc__)
cli.add_argument('backend', choices=['megatron', 'torchtitan'])
cli.add_argument('case', help='Primus experiment YAML or TorchTitan family/flavor')
cli.add_argument('--rotate', action='store_true', help='negative control: return each output to the next local token')
a = cli.parse_args()
rank = int(os.environ['LOCAL_RANK'])
torch.cuda.set_device(rank)
torch.manual_seed(81)
if a.backend == 'megatron':
    from primus.core.runtime.train_runtime import PrimusRuntime
    from megatron.training.utils import unwrap_model

    rt = PrimusRuntime(SimpleNamespace(config=str(Path(a.case).resolve()), data_path='./data', backend_path=os.environ['MEGATRON_PATH']))
    model = unwrap_model(rt.setup_model_only().model)[0]
    layer = next(m for m in model.modules() if getattr(m, 'token_dispatcher', None) is not None)
    c = layer.config
    assert c.expert_model_parallel_size == 2 and c.moe_expert_capacity_factor is None
    assert not c.moe_router_force_load_balancing and c.tensor_model_parallel_size == 1
    width = c.hidden_size
else:
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor.parallel import parallelize_module
    from torchtitan.config import JobConfig
    from torchtitan.distributed.expert_parallel import ExpertParallel
    from torchtitan.protocols.train_spec import get_train_spec

    dist.init_process_group('nccl')
    family, flavor = a.case.split('/')
    spec = get_train_spec(family)
    cfg = spec.model_args[flavor]
    cfg.update_from_config(JobConfig())
    with torch.device('meta'):
        blocks = spec.model_cls(cfg).layers.values()
        layer = next(b.moe for b in blocks if getattr(b, 'moe_enabled', False))
    layer.bfloat16().to_empty(device='cuda')
    with torch.no_grad():
        layer.init_weights(.02, torch.device('cuda'))
    if layer.router.gate.bias is not None:
        torch.nn.init.zeros_(layer.router.gate.bias)  # defined fixture, not an initialization test
    parallelize_module(layer.experts, init_device_mesh('cuda', (2,), mesh_dim_names=('ep',)), ExpertParallel())
    width = cfg.dim

assert dist.get_world_size() == 2
layer.eval()  # no auxiliary balancing loss in the VJP
layer.requires_grad_(False)
torch.manual_seed(123 + rank)
x = torch.randn(32, width, device='cuda', dtype=torch.bfloat16, requires_grad=True)
if a.backend == 'megatron' and type(layer).__name__ != 'DeepseekV4MoE':
    y, bias = layer(x[:, None])
    assert bias is None
    y = y[:, 0]
else:
    y = layer(x[None])[0]
assert y.shape == x.shape
if a.rotate:
    y = y.roll(1, 0)
v = torch.zeros_like(y)
if rank == 0:
    v[3] = torch.randn_like(v[3])
g, = torch.autograd.grad(y, x, v)
on = g[3].float().norm().item() if rank == 0 else 0.
off = g.detach().clone()
if rank == 0:
    off[3].zero_()
metrics = torch.tensor([on, off.abs().max().item(), not bool(y.isfinite().all() and g.isfinite().all())], device='cuda')
dist.all_reduce(metrics, op=dist.ReduceOp.MAX)
on, off, nonfinite = metrics.tolist()
passed = on > 0 and off == 0 and not nonfinite
if rank == 0:
    experts = cfg.moe_args.num_experts if a.backend == 'torchtitan' else c.num_moe_experts
    record = dict(case=a.case, layer=type(layer).__name__, experts=experts, width=width,
                  rotate=a.rotate, target_norm=on, other_max=off, nonfinite=bool(nonfinite), passed=passed)
    os.write(1, ('LOCALITY ' + json.dumps(record) + '\n').encode())
dist.destroy_process_group()
raise SystemExit(int(not passed))
