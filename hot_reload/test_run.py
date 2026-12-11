"""CPU end-to-end controls for the hot/cold verifier."""

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory


class ReplayTest(unittest.TestCase):
    def test_rank_scoped_hit_and_failed_controls(self):
        runner = Path(__file__).with_name('run.py').resolve()
        for case in ('match', 'no-hit', 'cold-drift'):
            with self.subTest(case=case), TemporaryDirectory() as directory:
                root = Path(directory)
                (root / 'workload.py').write_text('''
import os
from pathlib import Path
import torch


def setup(device):
    rank = int(os.environ['LOCAL_RANK'])
    seen = Path(f'seen-{rank}')
    x = torch.tensor([2 if rank == 1 and seen.exists() and os.environ['CASE'] == 'cold-drift' else 1])
    seen.touch()
    state = {'call': torch.neg, 'hits': 0, 'owner': rank == 0 and os.environ['CASE'] != 'no-hit'}
    return state, lambda: (state['call'](x),), lambda: state['hits']
''')
                (root / 'candidate.py').write_text('''
def prepare(state):
    if not state['owner']:
        return lambda: None, lambda: None
    original = state['call']

    def alternate(x):
        state['hits'] += 1
        return -x

    return lambda: state.update(call=alternate), lambda: state.update(call=original)
''')
                result = subprocess.run([sys.executable, str(runner), 'workload.py', 'candidate.py',
                                         '--device', 'cpu', '--hot-first'], cwd=root, env=dict(os.environ, CASE=case),
                                        capture_output=True, text=True, timeout=60)
                if case == 'match':
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual([r['hot']['hits'] for r in json.loads(result.stdout)['ranks']], [1, 0])
                else:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertEqual(result.stdout, '')
                    self.assertIn('matching, nonempty candidate witnesses' if case == 'no-hit'
                                  else 'rank 1: hot B differs from cold B', result.stderr)
