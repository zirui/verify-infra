"""RoPE preserves same-position inner products. Replay Primus DeepSeek classic on CPU."""
import copy
import json
import math
from pathlib import Path

import torch
from primus.backends.torchtitan.patches.turbo.attention_patches import patch_turbo_attention
from primus.core.patches import PatchContext
from primus.core.utils.logger import LoggerConfig, setup_logger

setup_logger(LoggerConfig(str(Path.cwd()), "verification", "local", "rope", "cpu", file_sink_level="CRITICAL"))
patch_turbo_attention(PatchContext("torchtitan", "setup"))
from primus.backends.torchtitan.models.deepseek_v3 import classic_deepseekv3_args
from primus.backends.torchtitan.models.deepseek_v3.model.model import MultiHeadAttention

args = copy.deepcopy(classic_deepseekv3_args["16B"])
args.dim = args.head_dim = 4
args.n_heads = args.q_head = args.n_kv_heads = 1
m = MultiHeadAttention(args).to(torch.bfloat16)
with torch.no_grad():
    for linear in (m.wq, m.wk, m.wv, m.wo):
        linear.weight.copy_(torch.eye(4))


class Tap(torch.nn.Module):
    def forward(self, q, k, v):
        self.q, self.k = q.detach().float(), k.detach().float()
        return v


tap = m.inner_attention = Tap()
x = torch.tensor([[[1, 0, 0, 0], [1, 0, 0, 0]]], dtype=torch.bfloat16)
with torch.no_grad():
    m(x, None, None)
rows = []
for pos in (0, 1):
    q, k = tap.q[0, pos, 0], tap.k[0, pos, 0]
    reference = torch.tensor([math.cos(pos), math.sin(pos), 0, 0])
    dot = (q @ k).item()
    ok = torch.allclose(q, reference, rtol=0, atol=0.005) and abs(dot - 1) <= 0.01
    rows.append(dict(position=pos, query=q.tolist(), reference=reference.tolist(), q_dot_k=dot,
                     status="pass" if ok else "mismatch"))
print(json.dumps(rows))
raise SystemExit(int(any(r["status"] != "pass" for r in rows)))
