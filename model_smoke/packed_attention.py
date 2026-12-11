"""Can changing the first packed segment affect a real attention layer's second segment?"""
import json
import sys

import numpy as np
import torch
from primus.backends.megatron.sft.forward_step import _build_packed_seq_params
from primus.backends.megatron.sft.packing import _build_packed_sequence
from probe_model import build

case, = sys.argv[1:]
_, model = build(case)
attn = model.decoder.layers[0].self_attention.eval().requires_grad_(False)
split, length = 48, 128
samples = [dict(length=n, input_ids=np.arange(n), loss_mask=np.ones(n)) for n in (split, length-split)]
pack = _build_packed_sequence([0, 1], samples, length, 0)
params = _build_packed_seq_params(pack['cu_seqlens'][None], pack['num_segments'][None], pack['max_sub_seqlen'][None], length, torch.device('cuda'))
assert params.cu_seqlens_q.tolist() == [0, split, length]
torch.manual_seed(47)
x = torch.randn(length, 1, model.config.hidden_size, device='cuda', dtype=torch.bfloat16, requires_grad=True)
changed = x.detach().clone()
changed[:split].neg_()
v = torch.randn_like(x[split:])
for strict in (False, True):
    kw = dict(attention_mask=None, packed_seq_params=params if strict else None)
    if not model.config.multi_latent_attention:
        kw['rotary_pos_emb'] = model.rotary_pos_emb(length if not strict else length-split, packed_seq=strict)
    y, _ = attn(x, **kw)
    y2, _ = attn(changed, **kw)
    g, = torch.autograd.grad(y[split:], x, v)
    delta = (y2[split:] - y[split:]).abs().max().item()
    off, on = g[:split].abs().max().item(), g[split:].abs().max().item()
    passed = bool(torch.isfinite(y).all() and torch.isfinite(y2).all() and torch.isfinite(g).all()) and on > 0 and ((delta == off == 0) if strict else (delta > 0 and off > 0))
    print('PACKED', json.dumps(dict(case=case, attention=type(attn).__name__, strict=strict, split=split, length=length, delta=delta, cross_grad=off, own_grad=on, passed=passed)), flush=True)
    assert passed
torch.distributed.destroy_process_group()
