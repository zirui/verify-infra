"""Small CPU differential checks of GPT-2 cached decode and one optimizer update."""
import argparse
import copy
import json

import torch
from transformers import GPT2Config, GPT2LMHeadModel

from tensor_check import compare

cli = argparse.ArgumentParser(description=__doc__)
cli.add_argument('mode', choices=['inference', 'training'])
cli.add_argument('--fault', action='store_true', help='drop prefix context or halve the gradient')
a = cli.parse_args()
torch.set_num_threads(1)
torch.manual_seed(23)
cfg = GPT2Config(vocab_size=32, n_positions=16, n_embd=16, n_layer=2, n_head=2,
                 resid_pdrop=0., embd_pdrop=0., attn_pdrop=0., attn_implementation='eager')
model = GPT2LMHeadModel(cfg)
reference = copy.deepcopy(model).double()
ids = torch.randint(32, (2, 8))
checks = {}
if a.mode == 'inference':
    model.eval()
    reference.eval()
    with torch.no_grad():
        cache = model(ids[:, :4], use_cache=True).past_key_values
        for pos in range(4, 8):
            out = model(ids[:, pos:pos+1], past_key_values=None if a.fault else cache, use_cache=True)
            cache = out.past_key_values
            gold = reference(ids[:, :pos+1], use_cache=False).logits[:, -1]
            checks[f'logits/{pos}'] = compare(out.logits[:, -1], gold, atol=1e-6, rtol=1e-5)
else:
    # Equal-length examples: averaging the two microbatch losses gives the batch mean.
    reference(ids, labels=ids).loss.backward()
    for batch in ids.split(1):
        (model(batch, labels=batch).loss / (4 if a.fault else 2)).backward()
    initial = {n: p.detach().clone() for n, p in model.named_parameters()}
    for m in (model, reference):
        torch.optim.AdamW(m.parameters(), lr=.01, eps=.1, weight_decay=0).step()
    for name, p in model.named_parameters():
        gold = reference.get_parameter(name)
        checks[f'grad/{name}'] = compare(p.grad, gold.grad, atol=1e-6, rtol=1e-5)
        checks[f'delta/{name}'] = compare(p.detach()-initial[name], gold.detach()-initial[name], atol=1e-7, rtol=1e-5)

print(json.dumps(dict(mode=a.mode, fault=a.fault, checks=checks)))
raise SystemExit(int(not all(c['passed'] for c in checks.values())))
