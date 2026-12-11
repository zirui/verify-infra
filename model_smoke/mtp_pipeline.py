"""Each call to a shared output layer owns its own activation and returning logit gradient."""
import argparse
import copy
import json
import os
from functools import partial

import torch
from probe_model import build

cli = argparse.ArgumentParser(description=__doc__)
cli.add_argument('case')
cli.add_argument('--head-only', action='store_true', help='diagnostic: disable deferral on non-head column projections')
a = cli.parse_args()
trainer, model = build(a.case)
from megatron.core.distributed.finalize_model_grads import finalize_model_grads
from megatron.core.pipeline_parallel import get_forward_backward_func
from pretrain_gpt import loss_func

c = model.config
assert c.mtp_num_layers == 1 and c.pipeline_model_parallel_size == 2
if a.head_only:
    from megatron.core.tensor_parallel.layers import ColumnParallelLinear
    assert c.defer_embedding_wgrad_compute
    for m in model.modules():
        if isinstance(m, ColumnParallelLinear) and m is not getattr(model, 'output_layer', None):
            m.config = copy.copy(m.config)
            m.config.defer_embedding_wgrad_compute = False
c.finalize_model_grads_func = finalize_model_grads
trainer.model[0].zero_grad_buffer()
products = []
if model.post_process:
    assert not model.share_embeddings_and_output_weights
    def capture(mod, inputs, output):
        h = inputs[0].detach()[:, 0].double()
        def backward(g):
            products.append(g[:, 0].double().T @ h)
        output[0].register_hook(backward)
    model.output_layer.register_forward_hook(capture)


def forward(batches, wrapped):
    seed = next(batches)
    ids = torch.randint(4096, (1, 129), generator=torch.Generator().manual_seed(seed)).cuda()
    pos = torch.arange(128, device='cuda')[None]
    mask = (pos % seed != 1).float()
    losses = wrapped(ids[:, :-1].contiguous(), pos, None, labels=ids[:, 1:].contiguous(), loss_mask=mask)
    return losses, partial(loss_func, mask)


get_forward_backward_func()(forward_step_func=forward, data_iterator=iter([3, 7]), model=trainer.model,
                            num_microbatches=2, seq_length=128, micro_batch_size=1, forward_only=False)
if model.post_process:
    assert len(products) == 4
    ref = sum(products)
    grad = model.output_layer.weight.main_grad.double()
    err = ((grad-ref).norm()/ref.norm()).item()
    result = dict(case=a.case, head_only=a.head_only, calls=len(products), deferred=c.defer_embedding_wgrad_compute, grad_norm=grad.norm().item(), reference_norm=ref.norm().item(), rel_l2=err, passed=err < .015)
    os.write(1, ('PIPELINE '+json.dumps(result)+'\n').encode())
    assert result['passed']
torch.distributed.destroy_process_group()
