"""Exercise the pinned Trainer.train_step itself, including its denominator; no parameter update."""
from contextlib import nullcontext
import json
from pathlib import Path
from types import SimpleNamespace as NS

import torch
from torchtitan.components.loss import cross_entropy_loss
from torchtitan.config import JobConfig
from torchtitan.protocols.train_spec import get_train_spec
from torchtitan.train import Trainer

assert torch.cuda.device_count() == 1
torch.manual_seed(20261207)
cfg = JobConfig()
cfg.training.seq_len, cfg.training.max_norm = 16, float("inf")
spec = get_train_spec("qwen3")
args = spec.model_args["0.6B"]
args.update_from_config(cfg)
torch.set_default_dtype(torch.bfloat16)
with torch.device("meta"):
    model = spec.model_cls(args)
torch.set_default_dtype(torch.float32)
model.to_empty(device="cuda")
with torch.no_grad():
    model.init_weights(buffer_device=torch.device("cuda"))

# Only the single-rank training step is under test; provide no-op lifecycle services.
trainer = object.__new__(Trainer)
trainer.device, trainer.step, trainer.ntokens_seen = torch.device("cuda"), 1, 32
trainer.model_parts, trainer.model_args, trainer.job_config = [model], args, cfg
trainer.gradient_accumulation_steps = 2
trainer.parallel_dims = NS(cp_enabled=False, pp_enabled=False, ep_enabled=False, dp_enabled=False,
                           dp_cp_enabled=False, get_optional_mesh=lambda name: None)
trainer.train_context, trainer.maybe_enable_amp = nullcontext, nullcontext()
trainer.loss_fn = cross_entropy_loss
trainer.optimizers = NS(zero_grad=model.zero_grad, step=lambda: None)
trainer.lr_schedulers = NS(schedulers=[NS(get_last_lr=lambda: [0.])], step=lambda: None)
trainer.checkpointer = NS(maybe_wait_for_staging=lambda: None)
metrics, outputs = [], []
trainer.metrics_processor = NS(should_log=lambda step: True, log=lambda *values, **kw: metrics.append(values))
def keep_logits(module, inputs, out):
    out.retain_grad()
    outputs.append(out)
model.register_forward_hook(keep_logits)

tokens = torch.randint(args.vocab_size, (2, 17))
labels = tokens[:, 1:].clone()
labels[0, :3] = labels[1, 5:] = -100
trainer.train_step(iter(({"input": x[:, :-1]}, y) for x, y in zip(tokens.split(1), labels.split(1))))
z = torch.cat([x.detach().double() for x in outputs]).requires_grad_()
y = labels.cuda()
valid = y != -100
rows = z[valid]
ref = (rows.logsumexp(-1) - rows.gather(1, y[valid][:, None]).squeeze(1)).mean()
g, = torch.autograd.grad(ref, z)
actual = torch.cat([x.grad for x in outputs]).double()
observed = metrics[0][1]
torch.testing.assert_close(actual, g, atol=2e-8, rtol=0.005)
assert abs(observed-ref.item()) <= 3e-5 and actual[~valid].count_nonzero() == 0
assert len(outputs) == 2 and model.norm.weight.grad.norm() > 0
result = dict(status="passed", entrypoint="torchtitan.train.Trainer.train_step", model="qwen3", flavor="0.6B",
              full_depth=True, layer_count=len(model.layers), param_count=sum(p.numel() for p in model.parameters()),
              valid_counts=valid.sum(-1).tolist(), gradient_accumulation_steps=2, microbatch=1, seq_len=16,
              loss=observed, fp64_ref_loss=ref.item(), loss_abs_error=abs(observed-ref.item()), loss_atol=3e-5,
              max_logit_grad_abs_error=(actual-g).abs().max().item(), grad_atol=2e-8, grad_rtol=0.005,
              masked_grad_max_abs=actual[~valid].abs().max().item(), model_dtype="bfloat16", optimizer_update=False,
              gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), hip=torch.version.hip)
Path("trainer-step.json").write_text(json.dumps(result, indent=2) + "\n")
