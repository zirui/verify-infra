"""Check decisions, not just the exit code of the SMT-LIB interpreter."""
import subprocess
import unittest
from pathlib import Path


class ProofDecisions(unittest.TestCase):
    def test_obligations_and_witnesses(self):
        expected = {'rotary/dot.smt2': ['sat', 'unsat', 'unsat'],
                    'expert_parallel/dispatch.smt2': ['sat', 'unsat'],
                    'expert_parallel/clip.smt2': ['unsat', 'unsat', 'sat']}
        for path, decisions in expected.items():
            with self.subTest(path=path):
                output = subprocess.check_output(['z3', Path(__file__).parent / path], text=True, timeout=30)
                self.assertEqual([s for s in output.splitlines() if s in ('sat', 'unsat', 'unknown')], decisions)
