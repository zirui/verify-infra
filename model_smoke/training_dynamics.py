"""Observe one real eager AdamW step on a small, dense, unsharded model."""
import torch


@torch.no_grad()
def observed_adamw_step(model, optimizer):
    """Call after backward. Compare the returned tensors before mutating either arm again."""
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    before = {n: p.clone() for n, p in params.items()}
    grads = {f'grad/{n}': p.grad.detach() for n, p in params.items()}
    grad_norm = torch.stack([g.double().norm() for g in grads.values()]).norm()
    optimizer.step()
    result = dict(grads, grad_norm=grad_norm)
    for n, p in params.items():
        result[f'delta/{n}'] = p - before[n]
        result[f'weight/{n}'] = p.detach()
        for k in ('exp_avg', 'exp_avg_sq', 'step'):
            result[f'{k}/{n}'] = optimizer.state[p][k]
    return result
