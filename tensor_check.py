"""Elementwise evidence for nonempty, real floating-point observations."""
import math

import torch


@torch.no_grad()
def compare(actual, reference, *, atol, rtol):
    """Compare on the reference scale; never broadcast or accept NaN/Inf."""
    if actual.shape != reference.shape or not reference.numel():
        raise ValueError(f"expected matching nonempty shapes: {actual.shape}, {reference.shape}")
    if not (actual.is_floating_point() and reference.is_floating_point()):
        raise TypeError("use exact comparison for discrete observations")
    if not all(math.isfinite(t) and t >= 0 for t in (atol, rtol)):
        raise ValueError("tolerances must be finite and nonnegative")
    actual, reference = actual.double(), reference.double()
    error = (actual - reference).abs()
    finite = error.isfinite()
    good = finite & (error <= atol + rtol * reference.abs())
    failures = int((~good).sum())
    return dict(passed=failures == 0, mismatched=failures, elements=error.numel(),
                max_abs=error.max().item() if finite.all() else None)
