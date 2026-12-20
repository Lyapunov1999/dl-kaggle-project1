import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from candidate_metrics import evaluate


class CandidateMetricsTest(unittest.TestCase):
    def test_pairing_uncovered_rows_and_gated_csv(self):
        # Original ranking 0,1,2,... by stable tie order. The fourth truth is outside K.
        y = torch.tensor([0, 1, 2, 7, 0])
        logits = torch.zeros(5, 10)
        scores = torch.tensor([[0., 2., 1.], [0., 2., 2.], [0., 1., 3.],
                               [0., 2., 1.], [1., 1., 1.]])
        gate = torch.tensor([False, True, True, False, True])
        hard = torch.tensor([False, True, True, True, False])
        with TemporaryDirectory() as folder:
            path = Path(folder) / "predictions.csv"
            result = evaluate([40, 11, 22, 13, 9], y, logits, scores, gate, hard, 3, path,
                              torch.tensor([0, 1, 2, 0, 1]))
            with path.open(newline="") as f:
                rows = list(csv.DictReader(f))
        json.dumps(result, allow_nan=False)
        self.assertEqual([int(r["rank"]) for r in rows], [1, 2, 3, 8, 1])
        self.assertEqual([int(r["direct"]) for r in rows], [1, 1, 2, 1, 0])
        self.assertEqual([int(r["gated"]) for r in rows], [0, 1, 2, 0, 0])
        self.assertEqual(rows[3]["covered"], "0")
        self.assertEqual(rows[2]["fold"], "2")
        self.assertEqual(rows[2]["candidate_3"], "2")
        self.assertEqual(rows[1]["margin"], "0.0")
        all_rows = result["all"]
        self.assertEqual(all_rows["n"], 5)
        self.assertEqual(all_rows["covered"], 4)
        self.assertEqual(all_rows["candidate_recall"], .8)
        direct = all_rows["direct"]
        self.assertEqual((direct["fixes"], direct["breaks"], direct["net"]), (2, 1, 1))
        self.assertEqual(direct["accuracy"], .6)
        self.assertEqual(direct["conditional_accuracy"], .75)
        self.assertEqual(direct["gap_pp"], 20.)
        self.assertEqual(direct["confusion"][7][1], 1)
        self.assertEqual(direct["worst_classes"], ["horse"])
        self.assertEqual(direct["recall"]["airplane"], .5)
        self.assertIsNone(direct["recall"]["dog"])
        self.assertEqual(direct["by_rank"]["2"], {"n": 1, "correct": 1, "rate": 1.})
        self.assertEqual(direct["by_rank"]["8"]["rate"], 0.)
        self.assertEqual(result["ordinary"]["direct"]["breaks"], 1)
        self.assertEqual(result["hard"]["gated"]["fixes"], 2)
        self.assertEqual(all_rows["gated"]["conditional_accuracy"], 1.)
        self.assertEqual(all_rows["gated"]["breaks"], 0)

    def test_coverage_ceiling_is_k_dependent(self):
        y = torch.arange(10)
        for k in (2, 3, 5):
            # Deliberately choose the last candidate, including on uncovered examples.
            scores = torch.arange(k).float().expand(10, k)
            result = evaluate(list(range(10)), y, torch.zeros(10, 10), scores,
                              torch.ones(10, dtype=torch.bool), None, k, None)
            self.assertEqual(set(result), {"all"})
            self.assertEqual(result["all"]["covered"], k)
            self.assertEqual(result["all"]["direct"]["by_rank"][str(k)]["correct"], 1)
            self.assertEqual(result["all"]["gated"]["conditional_accuracy"], 1 / k)

    def test_absent_groups_and_no_coverage_are_not_zero_accuracy_claims(self):
        result = evaluate([1], torch.tensor([9]), torch.zeros(1, 10), torch.zeros(1, 2),
                          torch.tensor([False]), torch.tensor([True]), 2, None)
        self.assertIsNone(result["hard"]["direct"]["conditional_accuracy"])
        self.assertEqual(result["hard"]["candidate_recall"], 0.)
        self.assertIsNone(result["ordinary"]["baseline"]["accuracy"])
        self.assertEqual(result["ordinary"]["direct"]["worst_classes"], [])
        self.assertIsNone(result["all"]["gated"]["by_rank"]["2"]["rate"])

    def test_invalid_id_mask_or_scores_rejected(self):
        y = torch.tensor([1, 2])
        logits = torch.zeros(2, 10)
        gate = torch.tensor([True, False])
        with self.assertRaises(ValueError):
            evaluate([0, 0], y, logits, logits[:, :2], gate, None, 2, None)
        with self.assertRaises(ValueError):
            evaluate([0, 1], y, logits, logits[:, :2], gate.long(), None, 2, None)
        with self.assertRaises(ValueError):
            evaluate([0, 1], y, logits, torch.full((2, 2), torch.nan), gate, None, 2, None)


if __name__ == "__main__":
    unittest.main()
