"""FLUX.1 single-block linear1 geometry, with real TorchAO FP8 forward/backward."""

import torch
from primus.backends.diffusion.models.registrations.flux import _flux_flydsl_scaled_mm
from torchao.float8 import convert_to_float8_training


def setup(device):
    torch.manual_seed(1024)
    layer = torch.nn.Sequential(torch.nn.Linear(3072, 21504, bias=False, device=device, dtype=torch.bfloat16))
    convert_to_float8_training(layer)
    x = torch.randn((16384, 3072), device=device, dtype=torch.bfloat16, requires_grad=True)
    hits = [0]

    def evaluate():
        layer.zero_grad(set_to_none=True)
        x.grad = None
        y = layer(x)[::257, ::257]
        loss = y.float().square().mean()
        loss.backward()
        return loss.detach(), y.detach().clone(), x.grad[::257, ::37].clone(), layer[0].weight.grad[::109, ::37].clone()

    return (_flux_flydsl_scaled_mm, hits), evaluate, lambda: hits[0]
