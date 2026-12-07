import unittest

from model import check


class LossNormalization(unittest.TestCase):
    def test_non_vacuous_bounds(self):
        for case, bases in (("token-sum", 819), ("element-mean", 27)):
            self.assertEqual(check(case), {"status": "bounded_pass", "contract": case, "basis_checks": bases})

    def test_double_division_has_witness_on_two_ranks(self):
        for case in ("token-sum", "element-mean"):
            result = check(case, extra_average=True)
            self.assertEqual((result["status"], result["ranks"]), ("counterexample", 2))
            self.assertNotEqual(result["observed"], result["expected"])

    def test_ragged_domain_separates_the_two_contracts(self):
        self.assertEqual(check("token-sum", ragged=True)["status"], "bounded_pass")
        witness = check("element-mean", ragged=True)
        self.assertEqual((witness["counts"], witness["observed"], witness["expected"]),
                         ((1, 2), "1/2", "1/3"))
