import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from data import CLASS_NAMES
from finetune_mistakes import audit_plan, metrics, plans
from mistake_pool import DIGEST, verify_oof
from train_hard import stratified_folds


class MistakeReplayTest(unittest.TestCase):
    def setUp(self):
        self.y = torch.arange(10).repeat(4500)
        self.wrong = torch.arange(len(self.y)) // 10 < 120 + 35 * self.y

    def test_pair_quotas_and_cap_over_entire_run(self):
        pair = plans(self.y, self.wrong)
        for name, idx in pair.items():
            record = audit_plan(idx, self.y, self.wrong, name)
            self.assertEqual(record["steps"], 90)
            self.assertEqual(record["total"], 36000)
            self.assertTrue(torch.equal(idx, plans(self.y, self.wrong)[name]))
        self.assertTrue(torch.equal(self.y[pair["balanced"]], self.y[pair["replay"]]))
        self.assertEqual(pair["balanced"].unique().numel(), 36000)
        self.assertTrue(self.wrong[pair["balanced"]].any())
        marks = self.wrong[pair["replay"]]
        self.assertEqual(int(marks.sum()), 9000)
        self.assertTrue((marks.sum(1) == 100).all())
        exposures = pair["replay"].flatten().bincount(minlength=len(self.y))
        self.assertEqual(int(exposures.max()), 8)
        for k in range(10):
            counts = exposures[(self.y == k) & self.wrong]
            self.assertLessEqual(int(counts.max() - counts.min()), 1)

    def test_scarcity_shortens_both_arms_without_overflow(self):
        pair = plans(self.y, self.wrong, cap=3)
        for arm, draw in pair.items():
            self.assertEqual(len(draw), 36)
            audit_plan(draw, self.y, self.wrong, arm, cap=3)
        bad = pair["replay"].clone()
        bad[1, 0] = bad[1, 1]
        with self.assertRaises(ValueError):
            audit_plan(bad, self.y, self.wrong, "replay")
        with self.assertRaises(ValueError):
            plans(self.y, self.wrong & (self.y != 1))

    def test_oof_uses_last_snapshot_and_rejects_overlap(self):
        labels = self.y[:60]
        folds = stratified_folds(labels)

        def record(k):
            idx = torch.where(folds == k)[0]
            scores = torch.zeros(3, len(idx), 10)
            scores[-1, :, k + 1] = 1
            return dict(indices=idx, logits=scores, config={"split_sha256": DIGEST})

        with patch("mistake_pool.torch.load", side_effect=[record(i) for i in range(3)]):
            pred, _ = verify_oof(Path("."), labels)
            self.assertTrue(torch.equal(pred, folds + 1))
        with patch("mistake_pool.torch.load", side_effect=[record(0), record(0)]):
            with self.assertRaises(ValueError):
                verify_oof(Path("."), labels)

    def test_row_recall_tied_minimum_and_total(self):
        y = torch.tensor([0, 1, 1, *range(2, 10)])
        pred = y.clone()
        pred[0:3] = 2
        result = metrics(y, pred)
        self.assertEqual(result["accuracy"], 8 / 11)
        self.assertEqual(result["worst_classes"], list(CLASS_NAMES[:2]))
        self.assertEqual(result["worst_recall"], 0)
        self.assertEqual(result["recall"][CLASS_NAMES[2]], 1)
        self.assertEqual(result["confusion_true_by_pred"][1][2], 2)


if __name__ == "__main__":
    unittest.main()
