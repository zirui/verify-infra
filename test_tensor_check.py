import math
import unittest

import torch

from tensor_check import compare


class TensorCheck(unittest.TestCase):
    def test_reference_scaled_and_inclusive(self):
        result = compare(torch.tensor([0., 12., 2.]), torch.tensor([1., 10., 0.]).double(), atol=1., rtol=.1)
        self.assertEqual(result, dict(passed=False, mismatched=1, elements=3, max_abs=2.))

    def test_nonfinite_is_not_agreement(self):
        t = torch.tensor([math.nan, math.inf, -math.inf])
        result = compare(t, t, atol=0, rtol=0)
        self.assertEqual(result, dict(passed=False, mismatched=3, elements=3, max_abs=None))

    def test_malformed_comparisons_are_not_numerical_witnesses(self):
        for actual, ref, tol in [(torch.ones(2), torch.ones(1), 0), (torch.empty(0), torch.empty(0), 0),
                                 (torch.ones(1), torch.ones(1), math.inf), (torch.ones(1), torch.ones(1), -1)]:
            with self.assertRaises(ValueError):
                compare(actual, ref, atol=tol, rtol=0)
        with self.assertRaises(TypeError):
            compare(torch.tensor(1), torch.tensor(1), atol=0, rtol=0)
