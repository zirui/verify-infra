"""Single-process model/CE/backward smoke. Launch one model per process (patches are global)."""
import argparse
import copy
import dataclasses
import hashlib
import importlib.metadata
import json
import math
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import torch
from torchtitan.components.loss import IGNORE_INDEX, cross_entropy_loss
from torchtitan.config import JobConfig
from torchtitan.protocols.train_spec import get_train_spec

cli = argparse.ArgumentParser(description=__doc__)
cli.add_argument("model")
cli.add_argument("flavor")
cli.add_argument("mode", choices=["upstream", "primus"])
cli.add_argument("--release-leaf-grads", action="store_true", help="free each weight gradient after measuring its norm")
options = cli.parse_args()
name, flavor, mode = options.model, options.flavor, options.mode
start = time.monotonic()
device = torch.device("cuda:0")
r = dict(model=name, flavor=flavor, mode=mode, seed=20261207,
         world_size=1, batch=2, seq_len=16,
         model_dtype="bfloat16", optimizer=False, compile_model=False, full_depth=True,
         script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


def smoke():
    assert torch.cuda.device_count() == 1
    r.update(torch=str(torch.__version__), hip=torch.version.hip, gpu=torch.cuda.get_device_name(device))
    cfg = JobConfig()
    cfg.training.seq_len = r["seq_len"]
    cfg.debug.moe_force_load_balance = name == "deepseek_v3"
    if mode == "primus":
        r["primus_turbo"] = importlib.metadata.version("primus-turbo")
        from primus.backends.torchtitan.patches.turbo.attention_patches import patch_turbo_attention
        from primus.backends.torchtitan.patches.turbo.gptoss_sink_attention_patches import patch_gptoss_sink_attention
        from primus.backends.torchtitan.patches.turbo.deepseek_v3_classic_attention_patches import patch_deepseek_v3_classic_attention
        from primus.backends.torchtitan.patches.turbo.moe_grouped_mm_patches import patch_torchtitan_moe
        from primus.backends.torchtitan.patches.dsv3_v022_perf_patches import patch_moe_bf16_combine
        from primus.backends.torchtitan.primus_turbo_extensions.primus_turbo_converter import replace_turbo_attention_modules
        from primus.core.patches import PatchContext
        from primus.core.utils.logger import LoggerConfig, setup_logger

        setup_logger(LoggerConfig(str(Path.cwd()), "smoke", "scratch", flavor, name, file_sink_level="CRITICAL"))
        params = SimpleNamespace(primus_turbo=SimpleNamespace(use_moe_fp8=False))
        ctx = PatchContext("torchtitan", "setup", model_name=name, extra={"module_config": SimpleNamespace(params=params)})
        patch_turbo_attention(ctx)
        if name == "gpt_oss":
            patch_gptoss_sink_attention(ctx)
        if name == "deepseek_v3":
            patch_deepseek_v3_classic_attention(ctx)
            patch_moe_bf16_combine(ctx)
        if name in ("deepseek_v3", "llama4"):
            patch_torchtitan_moe(ctx)

    spec = get_train_spec(name)
    args = copy.deepcopy(spec.model_args[flavor])
    r["registry_args"] = dataclasses.asdict(args)
    args.update_from_config(cfg)
    r["run_args"] = dataclasses.asdict(args)
    torch.manual_seed(r["seed"])
    torch.set_default_dtype(torch.bfloat16)
    with torch.device("meta"):
        model = spec.model_cls(args)
        if mode == "primus" and name != "gpt_oss":
            replace_turbo_attention_modules(model, fp8_config=None)
    torch.set_default_dtype(torch.float32)
    model.to_empty(device=device)
    with torch.no_grad():
        model.init_weights(buffer_device=device)
        if name == "gpt_oss":
            # Titan initializes router.gate.weight but not its optional bias after to_empty().
            for block in model.layers.values():
                block.moe.router.gate.bias.zero_()
            r["router_gate_bias_init"] = "zero"
    params = dict(model.named_parameters())
    r.update(layer_count=len(model.layers), param_count=sum(p.numel() for p in params.values()),
             model_class=type(model).__module__ + "." + type(model).__name__,
             attention_class=type(model.layers["0"].attention).__module__ + "." + type(model.layers["0"].attention).__name__,
             param_tensors=len(params), weight_dtypes=sorted({str(p.dtype) for p in params.values()}))
    assert len(model.layers) == args.n_layers
    if getattr(args, "enable_weight_tying", False):
        assert model.tok_embeddings.weight is model.output.weight
    tokens = torch.randint(0, args.vocab_size, (r["batch"], r["seq_len"] + 1), device=device)
    labels = tokens[:, 1:].clone()
    labels[0, :3] = labels[1, 5:] = IGNORE_INDEX
    masks = None
    if mode != "primus" and args.attn_type == "flex":
        masks = model.get_attention_masks(tokens[:, :-1], SimpleNamespace(eos_id=-1))
    r["bf16_autocast"] = mode == "primus" and name == "deepseek_v3"
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=r["bf16_autocast"]):
        logits = model(tokens[:, :-1].contiguous(), attention_masks=masks)
    logits.retain_grad()
    valid = labels != IGNORE_INDEX
    term = [cross_entropy_loss(x, y) for x, y in zip(logits.split(1), labels.split(1))]
    loss = sum(term) / valid.sum().float()

    # Independent double-precision logsumexp/gather reference: no cross_entropy or log_softmax.
    z = logits.detach().double().requires_grad_()
    v = z[valid]
    ref = (v.logsumexp(-1) - v.gather(1, labels[valid][:, None]).squeeze(1)).mean()
    (ref_grad,) = torch.autograd.grad(ref, z)
    norms = {}
    def measure(p):
        norms[id(p)] = torch.linalg.vector_norm(p.grad, dtype=torch.float32)
        if options.release_leaf_grads:
            p.grad = None  # Full backward; free each completed leaf gradient to fit on one GPU.
    for p in params.values():
        p.register_post_accumulate_grad_hook(measure)
    loss.backward()
    grad = logits.grad.double()
    all_norms = torch.stack(list(norms.values()))
    r.update(valid_counts=valid.sum(-1).tolist(), loss=loss.item(), reference_loss=ref.item(),
             loss_abs_error=abs(loss.item()-ref.item()), loss_atol=3e-5, loss_rtol=0,
             logit_grad_max_abs_error=(grad-ref_grad).abs().max().item(), grad_atol=2e-8, grad_rtol=0.005,
             masked_logit_grad_max_abs=grad[~valid].abs().max().item(), gradient_tensors=len(norms),
             all_param_grad_norms_finite=bool(all_norms.isfinite().all()), param_grad_norm=all_norms.norm().item(),
             gradient_retention="discard_after_measure" if options.release_leaf_grads else "retain",
             logits_dtype=str(logits.dtype), logits_shape=list(logits.shape))
    torch.testing.assert_close(loss.double(), ref, atol=r["loss_atol"], rtol=0)
    torch.testing.assert_close(grad, ref_grad, atol=r["grad_atol"], rtol=r["grad_rtol"])
    assert r["masked_logit_grad_max_abs"] == 0
    assert len(norms) == len(params) and r["all_param_grad_norms_finite"] and r["param_grad_norm"] > 0


try:
    smoke()
    r["status"] = "passed"
except Exception as exc:
    traceback.print_exc()
    r.update(status="failed", error=f"{type(exc).__name__}: {exc}")
finally:
    r.update(seconds=time.monotonic()-start, peak_allocated_bytes=torch.cuda.max_memory_allocated())
    for k, v in list(r.items()):
        if isinstance(v, float) and not math.isfinite(v):
            r[k] = str(v)
    Path(f"{name}.{flavor}.{mode}.json").write_text(json.dumps(r, indent=2, allow_nan=False) + "\n")
    print(r["status"], flush=True)
sys.exit(r["status"] != "passed")
