import json
import subprocess
import sys
import unittest

import torch

from model_smoke.training_dynamics import observed_adamw_step


class TrainingDynamics(unittest.TestCase):
    def test_observations_on_a_different_model(self):
        model = torch.nn.Linear(2, 1, bias=False)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
        model(torch.tensor([3., 4.])).backward()
        before = model.weight.detach().clone()
        obs = observed_adamw_step(model, optimizer)
        self.assertEqual(obs['grad_norm'].item(), 5.)
        self.assertEqual(obs['step/weight'].item(), 1)
        self.assertTrue(torch.equal(obs['delta/weight'], model.weight - before))
        self.assertGreater(obs['delta/weight'].norm().item(), 0.)

    def test_first_divergence(self):
        for flags in ([], ['--reset-moment']):
            with self.subTest(flags=flags):
                run = subprocess.run([sys.executable, '-m', 'model_smoke.gpt2_replay', 'training', '--steps', '3', *flags],
                                     capture_output=True, text=True, timeout=60)
                self.assertEqual(run.returncode, int(bool(flags)), run.stderr)
                rows = [json.loads(line) for line in run.stdout.splitlines()]
                self.assertEqual([r['step'] for r in rows], [1, 2, 3])
                failed = [{k.split('/')[0] for k, v in r['checks'].items() if not v['passed']} for r in rows]
                self.assertEqual(failed[0], set())
                if flags:
                    self.assertEqual(failed[1], {'exp_avg', 'delta', 'weight'})
                    self.assertIn('loss', failed[2])
                else:
                    self.assertFalse(any(failed))
