"""Scratch initialization with a fixed seed must erase prior router storage."""
import sys

import torch
from torchtitan.protocols.train_spec import get_train_spec

family, flavor = sys.argv[1].split('/')
spec = get_train_spec(family)
cfg = spec.model_args[flavor]
with torch.device('meta'):
    blocks = spec.model_cls(cfg).layers.values()
    router = next(b.moe.router for b in blocks if getattr(b, 'moe_enabled', False))
router.bfloat16().to_empty(device='cuda')
torch.manual_seed(123)
x = torch.randn(8, cfg.dim, device='cuda', dtype=torch.bfloat16) / 16
with torch.no_grad():
    states, routes, controls = [], [], []
    for sign in (-1, 1):
        for p in router.parameters():
            p.fill_(sign)
        bias = router.gate.bias
        if bias is not None:
            # A common shift would hide stale bias from softmax/top-k.
            bias.copy_(sign * torch.linspace(-4, 4, len(bias), device=bias.device))
        torch.manual_seed(81)
        router.init_weights(.02)
        states.append({n: p.clone() for n, p in router.named_parameters()})
        routes.append(router(x)[1].sort().values)
        if router.gate.bias is not None:
            router.gate.bias.zero_()
        controls.append(router(x)[1].sort().values)
changed = [n for n in states[0] if not torch.equal(states[0][n], states[1][n])]
count = (routes[0] != routes[1]).any(1).sum().item()
assert torch.equal(controls[0], controls[1]), 'zero-bias control did not restore routes'
print(f'{family}/{flavor}: different parameters={changed}, changed route sets={count}/{len(x)}, after control=0/{len(x)}')
raise SystemExit(int(bool(changed) or count != 0))
