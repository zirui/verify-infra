"""One native FSDP2 LLM update; TorchTitan supplies only the model definition."""
import argparse
import json
import os
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy
from torch.distributed.tensor import Shard
from torchtitan.config import JobConfig
from torchtitan.protocols.train_spec import get_train_spec

cli = argparse.ArgumentParser(description=__doc__)
cli.add_argument('model')
cli.add_argument('flavor')
opt = cli.parse_args()
rank = int(os.environ['LOCAL_RANK'])
torch.cuda.set_device(rank)
dist.init_process_group('nccl')
assert dist.get_world_size() == 2
cfg = JobConfig()
cfg.training.seq_len = 32
spec = get_train_spec(opt.model)
a = spec.model_args[opt.flavor]
a.update_from_config(cfg)
torch.manual_seed(42)
with torch.device('meta'):
    model = spec.model_cls(a)
model.to_empty(device='cuda')
with torch.no_grad():
    model.init_weights(buffer_device=torch.device('cuda'))
policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
for layer in model.layers.values():
    fully_shard(layer, mp_policy=policy)
fully_shard(model, mp_policy=policy)
lr, eps = .002, .01
adam = torch.optim.AdamW(model.parameters(), lr=lr, eps=eps, weight_decay=0, fused=True)
# Probe row never occurs in inputs (so tied embeddings add no input-side term).
probe = a.vocab_size - 2
p = model.output.weight
assert p.placements == (Shard(0),) and p.to_local().shape[0] * 2 == p.shape[0]


def read_row(tensor):
    # The penultimate vocabulary row lives on the last shard. Never gather the head matrix.
    row = tensor.to_local().detach()[-2].clone()
    dist.broadcast(row, src=1)
    return row


before = read_row(p)
x = torch.randint(probe, (1, 33), generator=torch.Generator().manual_seed(13+rank)).cuda()
y = x[:, 1:].clone()
y[:, :17 if rank else 3] = -100
y[:, -1] = probe
count = (y != -100).sum()
dist.all_reduce(count)
hidden = []
model.output.register_forward_pre_hook(lambda _, args: hidden.append(args[0].detach()))
tokens = x[:, :-1].contiguous()
masks = model.get_attention_masks(tokens, SimpleNamespace(eos_id=-1)) if a.attn_type == 'flex' else None
z = model(tokens, attention_masks=masks)
loss = torch.nn.functional.cross_entropy(z.float().flatten(0, 1), y.flatten(), reduction='sum')
(loss * (2 / count)).backward()  # FSDP averages ranks, objective averages valid tokens
with torch.no_grad():
    residual = (z.double().softmax(-1)[..., probe] - (y == probe).double()) * (y != -100)
    ref = (hidden[0].double() * residual[..., None]).sum((0, 1))
    dist.all_reduce(ref)
    ref /= count
    g = read_row(p.grad)
    grad_rel = ((g-ref).norm()/ref.norm()).item()
    adam.step()
    delta = read_row(p) - before
    expected = -lr * ref / (ref.abs() + eps)
    delta_rel = ((delta-expected).norm()/expected.norm()).item()
    passed = grad_rel < .015 and delta_rel < .015 and delta.norm().item() > 0
    if rank == 0:
        print('NATIVE_RESULT', json.dumps(dict(model=opt.model, flavor=opt.flavor, layers=len(model.layers),
              ranks=2, global_tokens=count.item(), row=probe, grad_rel_l2=grad_rel, delta_rel_l2=delta_rel,
              delta_norm=delta.norm().item(), passed=passed, torch=str(torch.__version__), hip=torch.version.hip)), flush=True)
dist.destroy_process_group()
raise SystemExit(int(not passed))
