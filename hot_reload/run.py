"""Verify a single-node hot/cold replay with a workload-owned execution witness."""

import argparse
import json
import os
import runpy
import subprocess
import sys
from datetime import timedelta
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import torch
import torch.distributed as dist


def worker(args, mode, root, digest):
    rank = int(os.environ['LOCAL_RANK'])
    device = torch.device('cuda', rank) if args.device == 'cuda' else torch.device('cpu')
    gpu = device.type == 'cuda'
    if gpu:
        torch.cuda.set_device(device)
    dist.init_process_group('nccl' if gpu else 'gloo', device_id=device if gpu else None,
                            timeout=timedelta(seconds=120))
    context, evaluate, hits = runpy.run_path(str(args.workload))['setup'](device)
    source = (root / 'candidate.py').read_bytes()
    if sha256(source).hexdigest() != digest:
        raise ValueError('candidate snapshot digest changed')

    def trial():
        result = evaluate()
        if gpu:
            torch.cuda.synchronize(device)
        return result

    record = {}
    if mode == 'hot':
        from rsi_infra.step_gap import StepGap

        gap = StepGap(args.workload.stem)
        baseline = trial()
        before = hits()
        dist.barrier()
        start = monotonic()
        published = root / 'published.py'
        if rank == 0:
            tmp = published.with_suffix('.tmp')
            tmp.write_bytes(source)
            tmp.replace(published)
        dist.barrier()
        install = monotonic()
        gap.activate_artifact(1, published, digest, context)
        record.update(publish_s=install - start, install_s=monotonic() - install)
    else:
        before = hits()
        start = float(os.environ['VERIFY_COLD_START'])
        namespace = {'__name__': f'candidate_{digest}'}
        exec(compile(source, str(args.candidate), 'exec'), namespace)
        apply, _ = namespace['prepare'](context)
        apply()

    evaluate_start = monotonic()
    result = trial()
    ready = monotonic()
    hit_count = hits() - before
    record.update(hits=hit_count, first_eval_s=ready - evaluate_start, first_result_s=ready - start)
    torch.save(result, root / f'{mode}-{rank}.pt')
    if mode == 'hot':
        gap.select(2, False)
        restored = trial()
        if hits() - before != hit_count:
            raise AssertionError(f'rank {rank}: candidate still runs after undo')
        torch.testing.assert_close(result, baseline, rtol=args.rtol, atol=args.atol)
        torch.testing.assert_close(restored, baseline, rtol=args.rtol, atol=args.atol)
    (root / f'{mode}-{rank}.json').write_text(json.dumps(record))
    dist.destroy_process_group()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('workload', type=Path)
    cli.add_argument('candidate', type=Path)
    cli.add_argument('--ranks', type=int, default=2)
    cli.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    cli.add_argument('--rtol', type=float, default=0)
    cli.add_argument('--atol', type=float, default=0)
    cli.add_argument('--hot-first', action='store_true')
    cli.add_argument('--worker', nargs=3, help=argparse.SUPPRESS)
    args = cli.parse_args()
    if args.worker:
        mode, root, digest = args.worker
        worker(args, mode, Path(root), digest)
        return

    with TemporaryDirectory(prefix='verify-reload-') as directory:
        root = Path(directory)
        source = args.candidate.read_bytes()
        digest = sha256(source).hexdigest()
        (root / 'candidate.py').write_bytes(source)
        launch = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--local-addr=127.0.0.1',
                  f'--nproc-per-node={args.ranks}', str(Path(__file__).resolve()), *sys.argv[1:]]
        for mode in (('hot', 'cold') if args.hot_first else ('cold', 'hot')):
            subprocess.run([*launch, '--worker', mode, directory, digest], check=True, stdout=sys.stderr,
                           env=dict(os.environ, VERIFY_COLD_START=str(monotonic())))
        ranks = []
        for rank in range(args.ranks):
            cold, hot = (torch.load(root / f'{mode}-{rank}.pt', map_location='cpu', weights_only=True)
                         for mode in ('cold', 'hot'))
            torch.testing.assert_close(hot, cold, rtol=args.rtol, atol=args.atol,
                                       msg=lambda detail: f'rank {rank}: hot B differs from cold B\n{detail}')
            ranks.append({mode: json.loads((root / f'{mode}-{rank}.json').read_text())
                          for mode in ('cold', 'hot')})
        cold_hits = [rank['cold']['hits'] for rank in ranks]
        hot_hits = [rank['hot']['hits'] for rank in ranks]
        if cold_hits != hot_hits or min(hot_hits) < 0 or not any(hot_hits):
            raise AssertionError(f'expected matching, nonempty candidate witnesses: cold={cold_hits}, hot={hot_hits}')
        print(json.dumps(dict(sha256=digest, workload=str(args.workload), ranks=ranks)))


if __name__ == '__main__':
    main()
