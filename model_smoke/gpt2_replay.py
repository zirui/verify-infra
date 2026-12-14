"""Small CPU differential checks of GPT-2 cached decode and AdamW training dynamics."""
import argparse
import copy
import json

import torch
from transformers import GPT2Config, GPT2LMHeadModel

from model_smoke.training_dynamics import observed_adamw_step
from tensor_check import compare

# Absolute floors for this FP32/FP64 replay, not defaults for other profiles.
ATOL = dict(loss=1e-6, grad_norm=1e-6, grad=1e-6, weight=1e-7, delta=1e-7,
            exp_avg=1e-7, exp_avg_sq=1e-10, step=0)

cli = argparse.ArgumentParser(description=__doc__)
cli.add_argument('mode', choices=['inference', 'training'])
fault = cli.add_mutually_exclusive_group()
fault.add_argument('--fault', action='store_true', help='drop prefix context or halve the gradient')
fault.add_argument('--reset-moment', action='store_true', help='zero candidate Adam first moments before update 2')
cli.add_argument('--steps', type=int, default=1, help='number of consecutive training updates')
a = cli.parse_args()
if a.steps < 1 or (a.mode == 'inference' and a.steps != 1) or (a.reset_moment and a.steps < 2):
    cli.error('use positive training steps; --reset-moment requires training --steps >= 2')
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
    optim = torch.optim.AdamW(model.parameters(), lr=.01, eps=.1, weight_decay=0)
    oracle = torch.optim.AdamW(reference.parameters(), lr=.01, eps=.1, weight_decay=0)
    passed = True
    batches = [ids] + [torch.randint(32, (2, 8)) for _ in range(1, a.steps)]
    for step, ids in enumerate(batches, 1):
        optim.zero_grad()
        oracle.zero_grad()
        logits = reference(ids, use_cache=False).logits[:, :-1]
        gold_loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 32), ids[:, 1:].reshape(-1))
        gold_loss.backward()
        losses = []
        for batch in ids.split(1):
            loss = model(batch, labels=batch).loss
            losses.append(loss.detach())
            (loss / (4 if a.fault else 2)).backward()
        observed_loss = torch.stack(losses).mean()
        if a.reset_moment and step == 2:
            for state in optim.state.values():
                state['exp_avg'].zero_()

        actual = observed_adamw_step(model, optim)
        gold = observed_adamw_step(reference, oracle)
        if actual.keys() != gold.keys():
            raise ValueError('candidate and reference named observations differ')
        actual['loss'], gold['loss'] = observed_loss, gold_loss.detach()
        checks = {key: compare(value, gold[key], atol=ATOL[key.split('/')[0]],
                               rtol=0 if key.startswith('step/') else 1e-5)
                  for key, value in actual.items()}
        step_passed = all(c['passed'] for c in checks.values())
        print(json.dumps(dict(mode=a.mode, step=step, passed=step_passed, fault=a.fault, reset_moment=a.reset_moment,
                              loss=observed_loss.item(), reference_loss=gold_loss.item(), checks=checks)))
        passed &= step_passed
    raise SystemExit(int(not passed))

print(json.dumps(dict(mode=a.mode, fault=a.fault, checks=checks)))
raise SystemExit(int(not all(c['passed'] for c in checks.values())))
