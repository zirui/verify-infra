"""One Primus FSDP2 AdamW update versus the unsplit packed-element objective."""

import argparse
import json

import torch
import torch.distributed as dist
from primus.backends.diffusion.distributed import setup_distributed
from primus.backends.diffusion.models.flux.train_pipeline import FluxFlowMatchTrainPipeline
from primus.backends.diffusion.trainers.fsdp2 import FSDP2Trainer

from tensor_check import compare


class Denoiser(torch.nn.Module):
    """One bias per packed channel keeps every parameter and gradient observable."""

    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.linspace(-0.5, 0.5, 64))

    def forward(self, img, **conditioning):
        return img + self.bias


class FlowLoss(torch.nn.Module):
    def __init__(self, dtype):
        super().__init__()
        self.compute_dtype = dtype
        self.dit = Denoiser()
        self.pipeline = FluxFlowMatchTrainPipeline()
        self.pipeline.cfg.autoencoder_shift_factor = 0.0

    def forward(self, batch, scheduler):
        torch.manual_seed(batch['seed'].item())
        return self.pipeline.compute_loss(dit=self.dit, batch=batch, model_config=self.pipeline.cfg,
                                          compute_dtype=self.compute_dtype)


def check(ragged, fp32, rank, world, local_rank):
    # Zero latents give the independent reference x=t*noise, target=noise.
    widths = [2, 4, 6, 8] if ragged else [4] * 4
    samples, residuals = [], []
    dtype = torch.float32 if fp32 else torch.bfloat16
    model = FlowLoss(dtype)
    initial = model.dit.bias.detach().double().clone()
    bias = initial.clone().requires_grad_()
    for i, width in enumerate(widths):
        seed = 101 + i
        mean = torch.zeros(16, 2, width)
        samples.append(dict(mean=mean, logvar=torch.full_like(mean, -torch.inf), seed=seed,
                            clip_encodings=torch.zeros(1), t5_encodings=torch.zeros(1, 1)))
        rng = torch.Generator(device='cuda').manual_seed(seed)
        shape = (1, *mean.shape)
        torch.randn(shape, generator=rng, device='cuda', dtype=dtype)  # zero-variance VAE draw
        noise = torch.randn(shape, generator=rng, device='cuda', dtype=dtype)
        packed = torch.nn.functional.pixel_unshuffle(noise, 2).movedim(1, -1).cpu().double()
        t = torch.rand((), generator=torch.Generator().manual_seed(seed)).to(dtype).item()
        residuals.append(((t - 1) * packed + bias).flatten())
    torch.cat(residuals).square().mean().backward()

    lr, eps = 0.02, 0.1  # finite epsilon makes the first AdamW delta sensitive to scale
    args = dict(gradient_accumulation_steps=2, shuffle=False, dataloader_num_workers=0,
                max_grad_norm=0, max_steps=1, learning_rate=lr, adam_epsilon=eps,
                weight_decay=0, bf16=not fp32, fsdp2_wrap_target='dit')
    trainer = FSDP2Trainer(model, args, samples, None, None, rank, world, local_rank)
    p = model.dit.bias
    assert p.to_local().numel() == 32  # reject an accidentally replicated test
    gradients = []
    trainer.optimizer.register_step_pre_hook(lambda *_: gradients.append(p.grad.full_tensor().cpu()))
    trainer.train()
    grad, = gradients
    delta = p.detach().full_tensor().cpu().double() - initial
    ref_delta = -lr * bias.grad / (bias.grad.abs() + eps)
    grad_tol, delta_tol = (1e-7, 1e-7) if fp32 else (5e-4, 1e-4)
    gradient = compare(grad, bias.grad, atol=grad_tol, rtol=1e-5)
    update = compare(delta, ref_delta, atol=delta_tol, rtol=1e-5)
    passed = gradient['passed'] and update['passed']
    if rank == 0:
        print(json.dumps(dict(mode='ragged' if ragged else 'equal', passed=passed, widths=widths,
                              dtype=str(dtype), ranks=world, shard_elements=p.to_local().numel(), steps=trainer.global_step,
                              max_gradient_error=gradient['max_abs'], max_delta_error=update['max_abs'],
                              gradient_mismatches=gradient['mismatched'], delta_mismatches=update['mismatched'],
                              max_abs_delta=delta.abs().max().item(), torch=str(torch.__version__),
                              hip=torch.version.hip, device=torch.cuda.get_device_name())), flush=True)
    return passed


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ragged', action='store_true')
    parser.add_argument('--fp32', action='store_true')
    args = parser.parse_args()
    rank, world, local_rank = setup_distributed()
    try:
        if world != 2:
            parser.error('launch with torchrun --nproc-per-node=2')
        passed = check(args.ragged, args.fp32, rank, world, local_rank)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
    raise SystemExit(int(not passed))
