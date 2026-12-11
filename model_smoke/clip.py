"""Known post-reduction gradients on one replicated weight and one expert per owner."""
import json
import math
import os
import sys

import torch
import torch.distributed as dist
from probe_model import build

case = sys.argv[1]
mark = sys.argv[2:] == ['--mark-shard']
assert mark or len(sys.argv) == 2
trainer, model = build(case)
c = model.config
ep, tp = c.expert_model_parallel_size, c.tensor_model_parallel_size
assert dist.get_world_size() == 2 and (ep, tp) in ((2, 1), (1, 2))
assert c.pipeline_model_parallel_size == 1
if tp == 2:
    assert c.expert_tensor_parallel_size == 2
rank = dist.get_rank()
params = dict(model.named_parameters())
dense = next(n for n in params if 'router.weight' in n and getattr(params[n], 'allreduce', True))
assert not getattr(params[dense], 'tensor_model_parallel', False)
expert = next(n for n in params if 'experts.' in n and ('linear_fc1.weight' in n))
assert c.gated_linear_unit and params[expert].shape == (2*c.moe_ffn_hidden_size//tp, c.hidden_size)
assert ep == 1 or not params[expert].allreduce
main_expert = getattr(params[expert], 'main_param', params[expert])
original_tag = main_expert.tensor_model_parallel
if mark:
    assert tp == 2
    main_expert.tensor_model_parallel = True  # diagnostic control on just the tagged shard
all_passed = True
for magnitude in (.01, 1.):
    trainer.model[0].zero_grad_buffer()
    values = [3 * magnitude, (4 if rank == 0 else 12) * magnitude]
    for n, value in zip((dense, expert), values):
        params[n].main_grad.flatten()[0] = value
    success, norm, _ = trainer.optimizer.step()
    expected_norm = math.hypot(3, 4, 12) * magnitude
    assert all(o.config.clip_grad == 1 for o in trainer.optimizer.chained_optimizers)
    expected = [v * min(1., 1 / (expected_norm + 1e-6)) for v in values]
    actual = [getattr(params[n], 'main_param', params[n]).grad.flatten()[0].item() for n in (dense, expert)]
    passed = success and math.isclose(norm, expected_norm, rel_tol=1e-5) and all(math.isclose(x, y, rel_tol=1e-5) for x, y in zip(actual, expected))
    os.write(1, ('CLIP '+json.dumps(dict(case=case, rank=rank, shape=list(params[expert].shape), original_tp_tag=original_tag, mark_shard=mark, optimizer=type(trainer.optimizer).__name__, dense=dense, expert=expert, before=values, after=actual, expected=expected, norm=norm, expected_norm=expected_norm, passed=passed))+'\n').encode())
    all_passed &= passed
dist.destroy_process_group()
raise SystemExit(int(not all_passed))
