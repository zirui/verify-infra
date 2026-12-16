"""Does Megatron's TP2 wgrad consumer see this round's sequence shards?"""
import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist
from megatron.core import parallel_state
from megatron.core.tensor_parallel import layers

cli = argparse.ArgumentParser(description=__doc__)
cli.add_argument('schedule', choices=['serial', 'deferred'])
cli.add_argument('--stale', action='store_true', help='feed the previous gather to wgrad on round 2')
a = cli.parse_args()
rank = int(os.environ['LOCAL_RANK'])
torch.cuda.set_device(rank)
dist.init_process_group('nccl')
assert dist.get_world_size() == 2 and rank == dist.get_rank()
parallel_state._set_global_memory_buffer()
gather = layers.dist_all_gather_func
prepare = layers.prepare_input_tensors_for_wgrad_compute


def scheduled_gather(*args, **kwargs):
    work = gather(*args, **kwargs)
    if kwargs.get('async_op') and a.schedule == 'serial':
        work.wait()  # same collective; put its stream dependency before dgrad as well
    return work


def consumer(dy, gathered):
    if a.stale and step == 1:
        gathered = snapshots[0]
    snapshots.append(gathered.detach().clone())
    return prepare(dy, gathered)


tokens, width = 32768, 1024
snapshots = []
weight = torch.ones(width, width, device='cuda', requires_grad=True)
dy = torch.ones(2 * tokens, 1, width, device='cuda')
dy[tokens:] = 2
with patch.object(layers, 'dist_all_gather_func', scheduled_gather), \
     patch.object(layers, 'prepare_input_tensors_for_wgrad_compute', consumer):
    for step in range(2):
        tag = 1 + 2 * step
        x = torch.full((tokens, 1, width), float(tag + rank), device='cuda', requires_grad=True)
        y = layers.LinearWithGradAccumulationAndAsyncCommunication.apply(
            x, weight, None, False, False, True, None, 0, dist.group.WORLD)
        # Forward used the same scratch buffer. Its contents must not stand in for backward's gather.
        layers.get_global_memory_buffer().get_tensor(y.shape, x.dtype, 'mpu').fill_(-1)
        weight.grad = None
        if step == 0:
            y.backward(dy)
        else:
            torch.cuda.synchronize()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                    torch.profiler.ProfilerActivity.CUDA]) as prof:
                y.backward(dy)
            trace = Path(f'{a.schedule}{"-stale" if a.stale else ""}-rank{rank}.json')
            prof.export_chrome_trace(str(trace))

assert len(snapshots) == 2
wrong = [(shard != tag + src).sum().item() for src, shard in enumerate(snapshots[1].chunk(2))]
wrong_wgrad = (weight.grad != tokens * (tag + 2 * (tag + 1))).sum().item()
# In this backward the first aten::mm is dgrad; the second is wgrad, concurrent with reduce-scatter.
events = json.loads(trace.read_text())['traceEvents']
kernels = [e for e in events if e.get('cat') == 'kernel']
ags = [e for e in kernels if e['args'].get('Collective name') == '_allgather_base']
mms = sorted((e for e in events if e.get('cat') == 'cpu_op' and e['name'] == 'aten::mm'), key=lambda e: e['ts'])
dgrads = [e for e in kernels if len(mms) == 2 and e['args'].get('External id') == mms[0]['args']['External id']]
overlap_us = None
if len(ags) == len(dgrads) == 1:
    ag, dg = ags[0], dgrads[0]
    overlap_us = round(max(0, min(ag['ts'] + ag['dur'], dg['ts'] + dg['dur']) - max(ag['ts'], dg['ts'])), 3)
rows = [None, None]
dist.all_gather_object(rows, dict(rank=rank, wrong_by_source=wrong, wrong_wgrad=wrong_wgrad, overlap_us=overlap_us))
passed = all(not any(row['wrong_by_source']) and not row['wrong_wgrad'] for row in rows)
covered = all(row['overlap_us'] is not None and (row['overlap_us'] > 0) == (a.schedule == 'deferred') for row in rows)
if rank == 0:
    print('WAIT_RESULT', json.dumps(dict(schedule=a.schedule, stale=a.stale, ranks=rows, semantics_passed=passed,
          schedule_covered=covered, tokens_per_rank=tokens, width=width,
          device=torch.cuda.get_device_name(), torch=str(torch.__version__), hip=torch.version.hip)), flush=True)
dist.destroy_process_group()
raise SystemExit(1 if not passed else 0 if covered else 2)
