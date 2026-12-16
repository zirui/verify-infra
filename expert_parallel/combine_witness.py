"""Observe the routed [token, expert, hidden] × [token, expert, 1] multiply."""
import torch
from torch.utils._python_dispatch import TorchDispatchMode


class ObserveMultiply(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.products = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if func == torch.ops.aten.mul.Tensor:
            x, w = args[:2]
            if isinstance(w, torch.Tensor) and x.ndim == 3 and w.shape == (*x.shape[:2], 1) and x.shape[2] > 1:
                self.products.append(dict(shape=list(out.shape), routed=str(x.dtype), scores=str(w.dtype),
                                          product=str(out.dtype), product_bytes=out.nbytes))
        return out
