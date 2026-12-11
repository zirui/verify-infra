"""At the shared LM head, main and next-depth losses must contribute their own outer products."""
import json
import sys

import torch
from probe_model import build

case, = sys.argv[1:]
_, model = build(case)
c = model.config
assert c.mtp_num_layers == 1 and not c.calculate_per_token_loss and not c.defer_embedding_wgrad_compute
assert not model.share_embeddings_and_output_weights and not getattr(c, 'use_mup', False)
model.requires_grad_(False)
w = model.output_layer.weight.requires_grad_(True)
heads = []
model.output_layer.register_forward_hook(lambda mod, args, out: heads.append((args[0].detach(), out[0].detach())))
for seed in (31, 97):
    heads.clear()
    w.grad = None
    ids = torch.randint(w.size(0), (1, 129), generator=torch.Generator().manual_seed(seed)).cuda()
    labels = ids[:, 1:].contiguous()
    mask = (torch.arange(128, device='cuda') % (3 if seed == 31 else 5) != 1)[None]
    loss = model(ids[:, :-1].contiguous(), torch.arange(128, device='cuda')[None], None, labels=labels, loss_mask=mask.float())
    ((loss * mask).sum()/mask.sum()).backward()
    aux, main = heads
    refs = []
    for (hidden, logits), depth, scale in ((main, 0, 1.), (aux, 1, c.mtp_loss_scaling_factor)):
        keep = mask[0, depth:]
        h = hidden[:128-depth, 0][keep].double()
        residual = logits[:128-depth, 0][keep].double().softmax(-1)
        residual.scatter_add_(1, labels[0, depth:][keep, None], -torch.ones_like(residual[:, :1]))
        refs.append((residual.T @ h) * (scale / h.size(0)))
    ref = sum(refs)
    err = (w.grad.double()-ref).norm()/ref.norm()
    omit = refs[1].norm()/ref.norm()
    passed = err.item() < .015 and omit.item() > .04
    print('MTP', json.dumps(dict(case=case, seed=seed, main_count=int(mask.sum()), aux_count=int(mask[:, 1:].sum()), rel_l2=err.item(), omit_aux_rel=omit.item(), passed=passed)), flush=True)
    assert passed
torch.distributed.destroy_process_group()
