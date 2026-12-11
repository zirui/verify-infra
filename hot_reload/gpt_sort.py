"""Real GPT-OSS Megatron/Primus identity sort binding, fixed GPU tensors."""

from collections import Counter

import torch
from megatron.core.transformer.moe import token_dispatcher as td


def setup(device):
    torch.manual_seed(1234)
    inputs = torch.randn((4096, 2880), device=device, dtype=torch.bfloat16)
    probs = torch.rand(4096, device=device)
    splits = torch.full((32,), 128, dtype=torch.long)
    identity = torch.arange(32)
    counts = Counter()

    def evaluate():
        x = inputs.detach().requires_grad_()
        p = probs.detach().requires_grad_()
        y, q = td.sort_chunks_by_idxs(x, splits, identity, probs=p)
        z, r = td.sort_chunks_by_idxs(x, splits, identity.flip(0), probs=p)
        (y[::67].float().mean() + q[::71].mean() + z[::73].float().mean() + r[::79].mean()).backward()
        return y[::67, ::37].detach().clone(), z[::73, ::37].detach().clone(), x.grad[::37, ::41].clone(), p.grad.clone()

    return counts, evaluate, lambda: counts['identity_hits']
