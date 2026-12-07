"""Read-only AdamW step witness, loaded only in the torchrun training rank."""
import os

if os.environ.get("LOCAL_RANK") == "0" and os.environ.get("WITNESS"):
    import json
    import torch
    from torch.optim.optimizer import register_optimizer_step_post_hook, register_optimizer_step_pre_hook

    sample = {}
    def local(t):
        return t.to_local() if hasattr(t, "to_local") else t

    def before(opt, args, kwargs):
        if isinstance(opt, torch.optim.AdamW):
            for idx, p in enumerate(opt.param_groups[0]["params"]):
                if p.ndim != 2 or p.shape[0] > 65536 or p.grad is None:
                    continue
                g = local(p.grad).detach().flatten()[:16384]
                j = g.abs().argmax().item()
                if g[j].item() != 0:
                    val = local(p).detach().flatten()[j]
                    sample[id(opt)] = val, dict(parameter_index=idx, shape=list(p.shape), index=j,
                                                before=val.item(), grad=g[j].item(), lr=float(opt.param_groups[0]["lr"]))
                    break

    def after(opt, args, kwargs):
        if id(opt) in sample:
            val, row = sample.pop(id(opt))
            row.update(after=val.item(), delta=val.item()-row["before"], optimizer=type(opt).__name__)
            with open(os.environ["WITNESS"], "a") as out:
                out.write(json.dumps(row) + "\n")

    register_optimizer_step_pre_hook(before)
    register_optimizer_step_post_hook(after)
