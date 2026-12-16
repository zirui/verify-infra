"""Run the Primus CLI and observe the first DeepSeek MoE weighted multiply on rank 0."""
import json
import os
import sys

import torch
from combine_witness import ObserveMultiply
from primus.cli.main import main
from torchtitan.models.moe.moe import MoE


def enter(module, args):
    if isinstance(module, MoE):
        mode.__enter__()
        pre.remove()


def leave(module, args, output):
    if isinstance(module, MoE):
        mode.__exit__(None, None, None)
        post.remove()
        product, = mode.products
        print('COMBINE_RESULT', json.dumps(product), flush=True)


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
    product, = mode.products
    print('COMBINE_RESULT', json.dumps(product), flush=True)
    raise SystemExit(int(product['product'] != 'torch.bfloat16'))

if os.environ['LOCAL_RANK'] == '0':
    pre = torch.nn.modules.module.register_module_forward_pre_hook(enter)
    post = torch.nn.modules.module.register_module_forward_hook(leave)
main()
