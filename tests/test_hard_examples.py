import unittest

import torch

from hard_audit import HISTORY, audit_rows
from train_hard import balance_weights, evidence, stratified_folds


class HardExamplesTest(unittest.TestCase):
    def test_stratified_cross_fitting(self):
        y = torch.arange(10).repeat_interleave(15)
        folds = stratified_folds(y)
        self.assertTrue(torch.equal(folds, stratified_folds(y)))
        for fold in range(3):
            self.assertEqual(y[folds == fold].bincount().tolist(), [5] * 10)
        self.assertEqual(sum(int((folds == k).sum()) for k in range(3)), len(y))

    def test_weighting_protects_consistent_high_margin_errors(self):
        margins = torch.tensor([[3., 1., -1., -5., 2.], [3., -1., -1., -4., 2.], [3., 3., 1., -3., .1]])
        logits = torch.stack((margins, torch.zeros_like(margins)), 2)
        missed, m, extreme, weight = evidence(logits, torch.zeros(5, dtype=torch.long))
        self.assertEqual(missed.tolist(), [0, 1, 2, 3, 0])
        self.assertEqual(extreme.tolist(), [False, False, False, True, False])
        torch.testing.assert_close(m, margins)
        torch.testing.assert_close(weight, torch.tensor([1., 1.3, 1.7, 1., 1.3]))

    def test_replay_draws_count_in_class_normalization(self):
        y = torch.tensor([0, 0, 1, 1])
        draw = torch.tensor([0, 1, 1, 2, 2, 3])
        w = balance_weights(torch.tensor([1., 1.7, 1.3, 1.]), y, draw)
        torch.testing.assert_close(torch.bincount(y[draw], w[draw]), torch.tensor([3., 3.]))
        self.assertAlmostEqual(float(w[1] / w[0]), 1.7, places=5)

    def test_trial_cannot_change_historical_cohorts_or_invent_competition_labels(self):
        logits = {name: torch.eye(10)[[0, int(i >= 4)]] for i, name in enumerate(HISTORY)}
        logits["trial"] = torch.eye(10)[[1, 1]]
        records, summary = audit_rows([1, 2], ["a", "b"], logits, torch.tensor([1, 1]))
        self.assertEqual(summary["all_wrong"], 1)
        self.assertEqual(summary["at_least_four_wrong"], 2)
        self.assertEqual(summary["unanimous_wrong"], 1)
        self.assertEqual(records[0]["wrong_count"], 7)
        unlabeled, stats = audit_rows([1, 2], ["a", "b"], logits)
        self.assertEqual(stats["disagreement"], 1)
        self.assertTrue(all("true_label" not in r and "wrong_count" not in r for r in unlabeled))
