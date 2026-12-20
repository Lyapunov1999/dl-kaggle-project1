import json
import unittest

import torch

from residual_metrics import summarize, uncertainty


class ResidualMetricsTest(unittest.TestCase):
    def setUp(self):
        self.y = torch.arange(10)
        # All classes tied: stable ordering gives true ranks 1 through 10.
        self.base = torch.zeros(10, 10)
        self.final = torch.nn.functional.one_hot(torch.tensor([1, 1, 2, 3, 4, 5, 2, 2, 3, 6]), 10).float()

    def test_unrestricted_fixes_include_true_ranks_below_five(self):
        r = summarize(self.y, self.base, self.final)
        json.dumps(r, allow_nan=False)
        self.assertEqual((r["fixes"], r["breaks"], r["net"], r["delta_pp"]), (5, 1, 4, 40))
        self.assertAlmostEqual(r["paired_exact_p"], 14 / 64)
        self.assertEqual(r["by_rank"]["6"]["correct"], 1)
        self.assertEqual(r["by_rank"]["1"]["correct"], 0)
        self.assertEqual(r["confusion"][0][1], 1)
        self.assertEqual(r["recall"]["airplane"], 0)
        self.assertEqual(r["recall"]["automobile"], 1)
        for k in (2, 3, 5):
            t = r["topk"][str(k)]
            self.assertEqual((t["n"], t["fixes"], t["rate"]), (k - 1, k - 1, 1.))
            self.assertEqual(t["coverage"], k / 10)
            self.assertGreaterEqual(t["final_coverage"], .5)

    def test_mask_removes_unobserved_classes_not_their_predictions(self):
        result = summarize(self.y, self.base, self.final, self.y == 0)
        self.assertEqual(result["n"], 1)
        self.assertEqual(result["worst_classes"], ["airplane"])
        self.assertIsNone(result["recall"]["automobile"])
        self.assertIsNone(result["topk"]["2"]["rate"])
        self.assertIsNone(result["by_rank"]["2"]["rate"])
        self.assertEqual(result["confusion"][0][1], 1)

    def test_paired_bootstrap_preserves_alignment_and_seed_variation(self):
        runs = [self.base, self.final, self.base]
        identical = uncertainty(self.y, runs, runs)
        self.assertEqual(identical["ci95_pp"], [0., 0.])
        res = uncertainty(self.y, self.base, runs)
        self.assertEqual(res, uncertainty(self.y, self.base, runs))
        self.assertEqual(res["seed_deltas_pp"], [0., 40., 0.])
        self.assertAlmostEqual(res["mean_delta_pp"], 40 / 3)
        self.assertAlmostEqual(res["sd_pp"], 40 / 3**.5)
        subset = uncertainty(self.y, self.base, [self.final] * 3, self.y == 1)
        self.assertEqual(subset["ci95_pp"], [100., 100.])
        json.dumps(res, allow_nan=False)

    def test_malformed_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            summarize(self.y, self.base, self.final[:, :5])
        with self.assertRaises(ValueError):
            summarize(self.y, self.base, self.final, self.y == 15)
        with self.assertRaises(ValueError):
            uncertainty(self.y, [self.base], [self.final] * 3)


if __name__ == "__main__":
    unittest.main()
