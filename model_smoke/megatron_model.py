"""One real model forward/backward, random weights and deterministic masked mock tokens."""
import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import torch
import yaml
from primus.core.runtime.train_runtime import PrimusRuntime

cli = argparse.ArgumentParser(description=__doc__)
cli.add_argument("experiment", type=Path)
cli.add_argument("--check", choices=["model", "weight-row", "update-row", "train"], default="model")
options = cli.parse_args()
path = options.experiment.resolve()
text = path.read_text()
cfg = yaml.safe_load(text)
try:
    fixture = json.loads(text)
except json.JSONDecodeError:
    pass  # An upstream YAML experiment is passed through unchanged.
else:
    if fixture != cfg:
        # PyYAML reads JSON numbers such as 1e-08 as strings. Primus re-reads this file.
        cfg = fixture
        scratch = tempfile.TemporaryDirectory()
        path = Path(scratch.name) / path.name
        path.write_text(yaml.safe_dump(cfg))
o = cfg["modules"]["pre_trainer"]["overrides"]
backend = os.environ["MEGATRON_PATH"]
world, rank = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("RANK", 0))
if options.check == "weight-row" and world != 1:
    cli.error("the tied-row oracle is for one data-parallel rank")
start = time.monotonic()
rt = PrimusRuntime(SimpleNamespace(config=str(path), data_path="./data", backend_path=backend))
if options.check == "train":
    if o.get("skip_train"):
        cli.error("optimizer check requires skip_train=false")
    # Primus skips the CUDA-only Megatron compile phase, including this CPU helper.
    import subprocess
    subprocess.run(["make", "-C", str(Path(backend) / "megatron/core/datasets")], check=True)
    rt.run_train_module("pre_trainer")
    sys.exit(0)
name, seq, vocab = cfg["exp_name"], o["seq_length"], o["vocab_size"] + 1
trainer = rt.setup_model_only()
from megatron.core.pipeline_parallel import get_forward_backward_func
from megatron.training import get_args
from megatron.training.utils import unwrap_model
from pretrain_gpt import forward_step

model = unwrap_model(trainer.model)[0]
args = get_args()
assert args.padded_vocab_size == vocab, (args.padded_vocab_size, vocab)
assert args.tensor_model_parallel_size == args.pipeline_model_parallel_size == args.context_parallel_size == 1
if options.check in ("weight-row", "update-row"):
    from tokenmean import verify
    verify(trainer, model, seq, vocab, update=options.check == "update-row")
    torch.distributed.destroy_process_group()
    sys.exit(0)
print("MODEL", type(model), sum(p.numel() for p in model.parameters()), type(model.decoder.layers[0]))
batch = torch.randint(vocab, (1, seq+1), generator=torch.Generator().manual_seed(12345 + rank))
mask = (torch.arange(seq) % 3 != 1)[None].float()
batch = dict(tokens=batch[:, :-1].contiguous(), labels=batch[:, 1:].contiguous(), loss_mask=mask,
             position_ids=torch.arange(seq)[None],
             attention_mask=torch.ones(1,1,seq,seq,dtype=torch.bool).triu(1))
oracle = {}
original = model.compute_language_model_loss
def observe(labels, logits):
    # Capture the tensor BEFORE Megatron CE; the reference never calls Megatron loss or backward.
    ref = logits.detach().float().clone().requires_grad_()
    ce = torch.nn.functional.cross_entropy(ref[:,0], labels[0], reduction="none")
    expected = (ce * mask[0].to(ce)).sum() / mask.sum().item()
    grad, = torch.autograd.grad(expected, ref)
    def check(actual):
        torch.testing.assert_close(actual.float(), grad, atol=1e-8, rtol=0.006)
        oracle["grad_max_abs"] = (actual.float()-grad).abs().max().item()
        oracle["masked_grad_max"] = actual[:,0][~mask[0].bool()].abs().max().item()
    logits.register_hook(check)
    out = original(labels, logits)
    torch.testing.assert_close(out[0].float(), ce, atol=3e-4, rtol=0)
    oracle.update(ce_max_abs=(out[0].float()-ce).abs().max().item(), reference_mean=expected.item())
    return out
model.compute_language_model_loss = observe
report, = get_forward_backward_func()(forward_step_func=forward_step, data_iterator=iter([batch]),
                                      model=trainer.model, num_microbatches=1, seq_length=seq,
                                      micro_batch_size=1, forward_only=False)
total, count = report["lm loss"].tolist()
assert count == mask.sum().item() and abs(total/count-oracle["reference_mean"]) < 3e-4
assert oracle["masked_grad_max"] == 0
emb_norm = model.embedding.word_embeddings.weight.grad[batch["tokens"][0,0]].float().norm().item()
assert torch.isfinite(torch.tensor(emb_norm)) and emb_norm > 0
torch.cuda.synchronize()
result = dict(model=name, rank=rank, world=world, layers=len(model.decoder.layers), model_class=type(model).__name__,
      hidden=model.config.hidden_size, heads=model.config.num_attention_heads,
      kv_groups=model.config.num_query_groups, head_dim=model.config.kv_channels,
      ffn=model.config.ffn_hidden_size, experts=model.config.num_moe_experts,
      moe_ffn=model.config.moe_ffn_hidden_size, topk=model.config.moe_router_topk,
      layer0_attn=type(model.decoder.layers[0].self_attention).__name__ if hasattr(model.decoder.layers[0], "self_attention") else None,
      compression=getattr(model.config,"compress_ratios",None), mtp=model.config.mtp_num_layers,
      softmax_type=model.config.softmax_type, activation=model.config.activation_func.__name__,
      window=model.config.window_size, expert_bias=model.config.moe_router_enable_expert_bias,
      bf16=model.embedding.word_embeddings.weight.dtype == torch.bfloat16,
      parameters=sum(p.numel() for p in model.parameters()), vocab=vocab, seq=seq,
      valid_tokens=count, mean=total/count, embedding_row_grad_norm=emb_norm, **oracle,
      peak_GiB=torch.cuda.max_memory_allocated()/2**30, elapsed_s=time.monotonic()-start)
os.write(1, ("SMOKE_RESULT "+json.dumps(result)+"\n").encode())
torch.distributed.destroy_process_group()
