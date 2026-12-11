"""Use Primus's FlyDSL FP8 forward GEMM for the target shape only."""

import torch
from torchao.float8 import float8_ops


def prepare(context):
    scaled_mm, hits = context
    original = float8_ops.addmm_float8_unwrapped

    def alternate(a, a_scale, b, b_scale, output_dtype, output_scale=None, bias=None, use_fast_accum=False):
        if ((a.shape[0], b.shape[1], a.shape[1]) == (16384, 21504, 3072)
                and output_dtype == torch.bfloat16 and output_scale is None and bias is None):
            output = scaled_mm(a, b, a_scale.reciprocal(), b_scale.reciprocal())
            hits[0] += 1
            return output
        return original(a, a_scale, b, b_scale, output_dtype, output_scale, bias, use_fast_accum)

    return (lambda: setattr(float8_ops, 'addmm_float8_unwrapped', alternate),
            lambda: setattr(float8_ops, 'addmm_float8_unwrapped', original))
