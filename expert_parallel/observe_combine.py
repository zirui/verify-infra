"""Run the Primus CLI and observe the first DeepSeek MoE weighted multiply on rank 0."""
import json
import os
import sys

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from primus.cli.main import main
from torchtitan.models.moe.moe import MoE


class ObserveMultiply(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if func == torch.ops.aten.mul.Tensor:
            x, w = args[:2]
            if isinstance(w, torch.Tensor) and x.ndim == w.ndim == 3 and x.shape[:2] == w.shape[:2] and x.shape[2] > w.shape[2] == 1:
                self.product_dtype = out.dtype
                print('COMBINE_RESULT', json.dumps(dict(shape=list(out.shape), routed=str(x.dtype),
                      scores=str(w.dtype), product=str(out.dtype))), flush=True)
        return out


def enter(module, args):
    if isinstance(module, MoE):
        mode.__enter__()
        pre.remove()


def leave(module, args, output):
    if isinstance(module, MoE):
        mode.__exit__(None, None, None)
        post.remove()


mode = ObserveMultiply()
if sys.argv[1:] == ['--smoke']:
    from primus.backends.torchtitan.patches.dsv3_v022_perf_patches import _moe_forward_bf16_combine
    from torchtitan.models.moe.moe import MoEArgs
    torch.manual_seed(81)
    with torch.device('cuda'), torch.no_grad():
        layer = MoE(MoEArgs(num_shared_experts=0, top_k=2, use_grouped_mm=False,
                            score_before_experts=False), 64, 32).bfloat16()
        layer.init_weights(.02, torch.device('cuda'))
        with mode:
            _moe_forward_bf16_combine(layer, torch.randn(1, 5, 64).bfloat16())
    raise SystemExit(int(mode.product_dtype != torch.bfloat16))

if os.environ['LOCAL_RANK'] == '0':
    pre = torch.nn.modules.module.register_module_forward_pre_hook(enter)
    post = torch.nn.modules.module.register_module_forward_hook(leave)
main()
