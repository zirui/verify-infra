"""Audit clipping after a real TP backward. Infer ownership from unpartitioned shapes, not optimizer flags."""
import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from probe_model import build

cli = argparse.ArgumentParser(description=__doc__)
cli.add_argument('case')
cli.add_argument('geometry', type=Path)
cli.add_argument('--norm-only', action='store_true', help='stop at the optimizer norm, before the fused scale kernel')
cli.add_argument('--mark-shards', action='store_true', help='control: tag physically split weights for optimizer norm accounting')
a = cli.parse_args()
trainer, model = build(a.case)
c = model.config
tp = c.tensor_model_parallel_size
assert c.expert_model_parallel_size == c.pipeline_model_parallel_size == 1 and dist.get_world_size() == tp
params = dict(model.named_parameters())
if tp == 1:
    a.geometry.write_text(json.dumps({n: p.numel() for n, p in params.items()}))
    dist.destroy_process_group()
    raise SystemExit(0)

from megatron.core.distributed.finalize_model_grads import finalize_model_grads
from megatron.core.pipeline_parallel import get_forward_backward_func
from pretrain_gpt import forward_step

logical = json.loads(a.geometry.read_text())
assert tp == 2 and logical.keys() == params.keys()
c.finalize_model_grads_func = finalize_model_grads
trainer.model[0].zero_grad_buffer()
ids = torch.randint(4096, (1, 129), generator=torch.Generator().manual_seed(31))
batch = dict(tokens=ids[:, :-1].contiguous(), labels=ids[:, 1:].contiguous(), loss_mask=torch.ones(1,128),
             position_ids=torch.arange(128)[None], attention_mask=torch.ones(1,1,128,128,dtype=torch.bool).triu(1))
get_forward_backward_func()(forward_step_func=forward_step, data_iterator=iter([batch]), model=trainer.model,
                            num_microbatches=1, seq_length=128, micro_batch_size=1, forward_only=False)
rank = dist.get_rank()
squares = torch.zeros(2, dtype=torch.float64, device='cuda')
missing = 0
for n, p in params.items():
    split = p.numel() != logical[n]
    assert not split or p.numel()*tp == logical[n]
    master = getattr(p, 'main_param', p)
    unmarked = split and not master.tensor_model_parallel
    if unmarked:
        missing += 1
        if a.mark_shards:
            master.tensor_model_parallel = True
    if split or rank == 0:
        sq = p.main_grad.double().square().sum()
        squares[0] += sq
        if rank and unmarked:
            squares[1] += sq

dist.all_reduce(squares)
ref = squares[0].sqrt().item()
assert ref > 1 and all(o.config.clip_grad == 1 for o in trainer.optimizer.chained_optimizers)
err = None
if a.norm_only:
    ok = not trainer.optimizer.prepare_grads()
    norm = trainer.optimizer.get_grad_norm()
else:
    p = next(p for n, p in params.items() if 'experts.linear_fc1.weight0' in n)
    before = p.main_grad.float().clone()
    ok, norm, _ = trainer.optimizer.step()
    expected = before / (ref+1e-6)
    err = ((p.main_param.grad-expected).norm()/expected.norm()).item()
passed = ok and abs(norm/ref-1) < 1e-4 and (err is None or err < 1e-4)
os.write(1, ('BACKWARD_CLIP '+json.dumps(dict(case=a.case, rank=rank, norm_only=a.norm_only, mark_shards=a.mark_shards, unmarked_tensors=missing, omitted_sq=squares[1].item(), reference_norm=ref, norm=norm, expert_rel=err, passed=passed))+'\n').encode())
dist.destroy_process_group()
raise SystemExit(int(not passed))
