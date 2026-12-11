"""Same-topology cold resume: compare the next full model and AdamW state byte-for-byte."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from torchtitan.components.checkpoint import CheckpointManager
from torchtitan.components.optimizer import OptimizersContainer
from torchtitan.config import JobConfig
from torchtitan.protocols.train_spec import get_train_spec

cli = argparse.ArgumentParser(description=__doc__)
cli.add_argument('phase', choices=['save', 'resume', 'reset-moments'])
cli.add_argument('scratch', type=Path)
cli.add_argument('--ep2', action='store_true', help='one Qwen3-30B-A3B MoE layer on two expert owners')
a = cli.parse_args()
rank = int(os.environ['LOCAL_RANK'])
torch.cuda.set_device(rank)
dist.init_process_group('nccl')
assert dist.get_world_size() == (2 if a.ep2 else 1)
torch.manual_seed(42 if a.phase == 'save' else 72)
cfg = JobConfig()
cfg.training.seq_len = 16
spec = get_train_spec('qwen3')
flavor = '30B-A3B' if a.ep2 else '0.6B'
args = spec.model_args[flavor]
args.update_from_config(cfg)
with torch.device('meta'):
    model = spec.model_cls(args)
    if a.ep2:
        model = model.layers['0'].moe
model.to_empty(device='cuda')
with torch.no_grad():
    if a.ep2:
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.tensor.parallel import parallelize_module
        from torchtitan.distributed.expert_parallel import ExpertParallel
        model.init_weights(.02, torch.device('cuda'))
        model.experts.use_grouped_mm = False
        parallelize_module(model.experts, init_device_mesh('cuda', (2,), mesh_dim_names=('ep',)), ExpertParallel())
    else:
        model.init_weights(buffer_device=torch.device('cuda'))
opts = OptimizersContainer([model], torch.optim.AdamW, dict(lr=.0001, foreach=False))
opt, = opts.optimizers
cfg.checkpoint.enable = True
cfg.checkpoint.interval = 1
step = torch.tensor(0)
manager = CheckpointManager({}, [model], opts, {}, {'probe_step': step}, cfg.checkpoint, None, str(a.scratch))
if a.phase == 'save':
    assert not Path(manager.folder).exists(), 'use a fresh scratch directory'
else:
    assert manager.load(1) and step.item() == 1
    if a.phase == 'reset-moments':
        for state in opt.state.values():
            state['exp_avg'].zero_()

for i in range(step.item() + 1, 3):
    rng = torch.Generator().manual_seed(i + 10*rank)
    opts.zero_grad()
    if a.ep2:
        x = torch.randn(1, 16, args.dim, generator=rng).cuda()
        loss = model(x).square().mean()
    else:
        tokens = torch.randint(args.vocab_size, (1, 17), generator=rng).cuda()
        loss = torch.nn.functional.cross_entropy(model(tokens[:, :-1])[0].float(), tokens[0, 1:])
    assert loss.isfinite()
    loss.backward()
    if a.ep2:
        for p in model.router.parameters():
            dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
        assert model.experts.w1.grad.to_local().norm() > 0
    opts.step()
    step.fill_(i)
    if i == 1:
        manager.save(i)

hashes = {k: hashlib.sha256() for k in ('weights', 'exp_avg', 'exp_avg_sq', 'step')}
for name, p in model.named_parameters():
    for k, digest in hashes.items():
        t = p if k == 'weights' else opt.state[p][k]
        if hasattr(t, 'to_local'):
            t = t.to_local()
        assert torch.isfinite(t).all()
        digest.update(name.encode())
        digest.update(t.detach().contiguous().cpu().numpy().tobytes())
result = {k: h.hexdigest() for k, h in hashes.items()}
ref = a.scratch / f'reference-{rank}.json'
if a.phase == 'save':
    ref.write_text(json.dumps(result))
match = result == json.loads(ref.read_text())
print('RESUME', json.dumps(dict(phase=a.phase, model='qwen3/'+flavor, rank=rank, layers=1 if a.ep2 else len(model.layers), loss=loss.item(), hashes=result, match=match)), flush=True)
dist.destroy_process_group()
raise SystemExit(int(not match))
