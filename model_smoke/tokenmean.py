"""Compare an output row after dense DDP reduction to its global-token CE derivative."""
import json
import os

import torch
from megatron.core.distributed.finalize_model_grads import finalize_model_grads
from megatron.core.pipeline_parallel import get_forward_backward_func
from pretrain_gpt import forward_step


def verify(trainer, model, seq, vocab, update=False):
    wrapper, = trainer.model
    config = model.config
    if not update:
        assert config.calculate_per_token_loss and model.share_embeddings_and_output_weights
    dist = torch.distributed
    rank, world = dist.get_rank(), dist.get_world_size()
    config.finalize_model_grads_func = finalize_model_grads
    config.no_sync_func = wrapper.no_sync
    wrapper.zero_grad_buffer()
    probe = vocab-2
    refs, masks, batches, hidden = [], [], [], []
    rng = torch.Generator().manual_seed(43631 + rank)
    local_counts = [17 + rank, 91 - 2 * rank]
    assert min(local_counts) > 0 and max(local_counts) <= seq
    for count in local_counts:
        x = torch.randint(probe, (1, seq+1), generator=rng)
        x[0,-1] = probe
        mask = torch.zeros(1,seq)
        mask[:,-count:] = 1
        masks.append(mask.cuda())
        batches.append(dict(tokens=x[:,:-1].contiguous(), labels=x[:,1:].contiguous(),
                            loss_mask=mask, position_ids=torch.arange(seq)[None],
                            attention_mask=torch.ones(1,1,seq,seq,dtype=torch.bool).triu(1)))
    model.output_layer.register_forward_pre_hook(lambda module, inputs: hidden.append(inputs[0].detach()))
    orig = model.compute_language_model_loss
    def observe(labels, logits):
        # ∂CE/∂W[probe] = Σ_s (p(probe|s) - 1[target_s==probe]) h_s .
        # This row has no input-embedding contribution and both batches predict it once.
        with torch.no_grad():
            residual = logits[:,0].float().softmax(-1)[:,probe] - (labels[0] == probe).float()
            refs.append(((residual * masks[len(refs)][0])[:,None] * hidden.pop()[:,0].float()).sum(0))
        return orig(labels, logits)
    model.compute_language_model_loss = observe
    reports = get_forward_backward_func()(forward_step_func=forward_step, data_iterator=iter(batches),
        model=trainer.model, num_microbatches=2, seq_length=seq, micro_batch_size=1, forward_only=False)
    counts = [int(x["lm loss"][1]) for x in reports]
    assert counts == local_counts
    weight = model.embedding.word_embeddings.weight if model.share_embeddings_and_output_weights else model.output_layer.weight
    actual = weight.main_grad[probe].float()
    expected = sum(refs)
    count = expected.new_tensor(sum(counts))
    wrong = (refs[0]/counts[0] + refs[1]/counts[1])/(2 * world)
    for tensor in (expected, count, wrong):
        dist.all_reduce(tensor)
    expected /= count
    rel = (actual-expected).norm()/expected.norm()
    wrong_rel = (actual-wrong).norm()/expected.norm()
    passed = rel.item() < .012 and wrong_rel.item() > .1
    result = {}
    if update:
        from megatron.training import get_args
        args = get_args()
        assert args.clip_grad == args.weight_decay == 0 and args.optimizer == 'adam'
        before = weight[probe].detach().float().clone()
        target = (before - args.lr * expected / (expected.abs() + args.adam_eps)).to(weight.dtype).float() - before
        success, _, _ = trainer.optimizer.step()
        delta = weight[probe].detach().float() - before
        error = (delta-target).norm()/target.norm()
        result.update(update_rel_l2=error.item(), delta_norm=delta.norm().item(), lr=args.lr, eps=args.adam_eps)
        assert success, 'optimizer skipped the update'
        passed = passed and error.item() < .05 and delta.norm().item() > 0
    os.write(1, ("TOKENMEAN_RESULT "+json.dumps(dict(**result, passed=passed, per_token=config.calculate_per_token_loss,
        rank=rank, world=world, counts=counts, global_tokens=int(count), probe_row=probe,
        grad_norm=actual.norm().item(), oracle_norm=expected.norm().item(),
        rel_l2=rel.item(), rel_l2_vs_microbatch_mean=wrong_rel.item(),
        peak_GiB=torch.cuda.max_memory_allocated()/2**30))+"\n").encode())
    assert passed, 'reduced output row differs from the global-token objective or control is inconclusive'
