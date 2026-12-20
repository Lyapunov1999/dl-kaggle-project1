import unittest

import torch
import torch.nn.functional as F

from iterative_replay import batch_plan, changes, paired_loss, pick
from refresh_folds import nested_predictions


class IterationTest(unittest.TestCase):
    def test_inner_teacher_never_saw_outer_or_query(self):
        folds = torch.arange(3).repeat(12)
        teachers = torch.arange(3)[:, None].expand(3, len(folds)).clone()
        for k in range(3):
            teachers[k, folds == k] = -1
        for excluded in range(3):
            blocked = teachers.clone()
            blocked[excluded] = -1
            result = nested_predictions(folds, blocked, excluded)
            self.assertTrue((result != folds[folds != excluded]).all())
            self.assertTrue((result != excluded).all())
            self.assertTrue((result >= 0).all())

    def test_draws_balanced_with_no_duplicate_and_matched_class_order(self):
        y = torch.arange(10).repeat(400)
        pred = y.clone()
        pred[:800] = (y[:800] + 1) % 10
        ordinary, _ = batch_plan(y, pred, 0, 8, 27)
        for quota in (4, 6, 8, 10):
            plan, info = batch_plan(y, pred, quota, 8, 27)
            self.assertTrue(torch.equal(y[ordinary], y[plan]))
            self.assertEqual(info["mistakes"], 80 * quota)
            for batch in plan:
                self.assertEqual(batch.unique().numel(), 400)
                self.assertEqual(y[batch].bincount().tolist(), [40] * 10)
                self.assertEqual(y[batch][y[batch] != pred[batch]].bincount().tolist(), [quota] * 10)
        with self.assertRaises(ValueError):
            batch_plan(y, pred, 10, 66, 27)

    def test_margin_only_on_wrong_predictions(self):
        z = torch.zeros(2, 10, requires_grad=True)
        y = torch.tensor([3, 2])
        pred = torch.tensor([5, 2])
        base = F.cross_entropy(z, y, label_smoothing=.12)
        extra = paired_loss(z, y, pred, .5) - base
        extra.backward()
        self.assertTrue(z.grad[0, 3] < 0 and z.grad[0, 5] > 0)
        self.assertTrue(torch.equal(z.grad[1], torch.zeros(10)))

    def test_focused_mistakes_change_only_within_class_mix(self):
        y = torch.arange(10).repeat(400)
        pred = y.clone()
        pred[:800] = (y[:800] + 1) % 10
        focus, audit = batch_plan(y, pred, 6, 10, 17, True)
        uniform, _ = batch_plan(y, pred, 6, 10, 17)
        self.assertTrue(torch.equal(y[focus], y[uniform]))
        self.assertEqual(audit["mistakes"], 600)
        for row in focus:
            counts = y[row][pred[row] != y[row]].bincount()
            self.assertEqual(counts.tolist(), [4, 4, 10, 11, 4, 11, 4, 4, 4, 4])

    def test_fixes_and_regressions_are_paired(self):
        y = torch.tensor([0, 0, 1, 1])
        old = torch.tensor([1, 0, 1, 0])
        new = torch.tensor([0, 0, 2, 1])
        self.assertEqual(changes(y, old, new), dict(n=4, correct=3, fixed=2, broken=1))

    def test_selection_uses_dev_only(self):
        def row(hits, worst, total):
            return dict(difficult=dict(correct=hits), metrics=dict(worst_recall=worst), all=dict(correct=total))

        best = row(22, .85, 2350)
        self.assertIs(pick([row(21, .91, 2400), row(22, .84, 2360), row(22, .85, 2340), best]), best)


if __name__ == "__main__":
    unittest.main()
