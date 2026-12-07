import unittest

from layout import layout


class SingleNodeLayout(unittest.TestCase):
    def test_ep_reuses_the_data_ranks(self):
        x = layout(8, 1, 1, 1, 8, 1, 1, -1, 2, 128)
        self.assertEqual((x["dp"], x["expert_shard_groups"], x["accumulation"]), (8, 1, 8))

    def test_titan_auto_batch_with_replication(self):
        x = layout(8, 1, 1, 2, 1, 1, 2, 2, 3, -1)
        self.assertEqual((x["dp"], x["global_batch"], x["accumulation"]), (4, 12, 1))

    def test_illegal_layouts_never_round_down(self):
        for dims, reason in [
                ((8, 1, 8, 1, 8, 1, 1, -1, 1, 256), "expert ranks"),
                ((8, 1, 1, 1, 1, 1, 1, -1, 3, 32), "global batch"),
                ((8, 1, 1, 1, 1, 1, 2, 8, 1, 8), "DP shard"),
                ((8, -1, -1, 1, 1, 1, 1, -1, 1, 8), "positive")]:
            with self.subTest(dims=dims), self.assertRaisesRegex(ValueError, reason):
                layout(*dims)
