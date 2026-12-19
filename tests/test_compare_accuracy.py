"""Verify frozen support cohort selection and paired development metrics."""

import unittest

import torch

from compare_accuracy import group_masks, low_support_mask, paired_deltas, paired_exact_p, summarize


class AccuracyComparisonTest(unittest.TestCase):
    def test_paired_test_counts_discordant_predictions_only(self):
        self.assertEqual(paired_exact_p(0, 0), 1)
        self.assertEqual(paired_exact_p(0, 6), 0.03125)
        self.assertEqual(paired_exact_p(6, 0), paired_exact_p(0, 6))

    def test_freezes_bottom_decile_using_training_center_and_stable_ties(self):
        fitting = torch.tensor([[3., 0.], [1., 0.], [2., 1.], [2., -1.]])
        development = torch.tensor([[3., 0.], [3., 1.], [3., 1.], *[[2., 1.]] * 7])
        self.assertEqual(low_support_mask(fitting, development).nonzero().flatten().tolist(), [1])

    def test_counts_pairing_within_each_fixed_cohort(self):
        targets = torch.tensor([3, 5, 2, 0])  # cat, dog, bird, airplane
        groups = group_masks(targets, torch.tensor([True, False, True, False]))
        baseline = {"six_view": torch.tensor([0, 5, 2, 0])}
        candidate = {"six_view": torch.tensor([3, 0, 2, 0])}
        score = summarize(candidate, targets, groups)["six_view"]
        self.assertEqual(score["groups"]["cat_dog_bird"], {"correct": 2, "total": 3, "accuracy": 2 / 3})
        self.assertEqual(score["confusion"][5][0], 1)  # Dog predicted as airplane.
        paired = paired_deltas(baseline, candidate, targets, groups)["six_view"]
        self.assertEqual(paired["validation"], dict(total=4, fixes=1, breaks=1, delta_pp=0.0, paired_exact_p=1.0))
        self.assertEqual(paired["low_support"], dict(total=2, fixes=1, breaks=0, delta_pp=50.0, paired_exact_p=1.0))
        self.assertEqual(paired["dog"], dict(total=1, fixes=0, breaks=1, delta_pp=-100.0, paired_exact_p=1.0))


if __name__ == "__main__":
    unittest.main()
