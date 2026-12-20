import unittest

import torch

from paired_replay import training_pairs
from rare_context import schedule
from replay_transfer import check_schedule
from split_support import neighbor_table
from train_dynamic import difficulty_bins


class DynamicReplayTest(unittest.TestCase):
    def test_replay_audit_rejects_mismatched_controls(self):
        y = dict(enumerate([0, 0, 1, 0, 0, 1, 1]))
        mistakes = dict(enumerate([3, 2, 2, 0, 0, 0, 0]))
        near = dict(additional_ids=[[0, 1, 2]], donor_ids=[[3, 4, 5]])
        control = dict(near, donor_ids=[[4, 3, 5]])
        report = check_schedule(near, control, y, mistakes)
        self.assertEqual(report["different_partners"], 2)
        for wrong in ([3, 4, 6], [5, 4, 3], [3, 1, 5]):
            with self.assertRaises(ValueError):
                check_schedule(near, dict(control, donor_ids=[wrong]), y, mistakes)
        with self.assertRaises(ValueError):
            check_schedule(near, dict(control, additional_ids=[[1, 0, 2]]), y, mistakes)

    def test_pairs_keep_the_same_reliable_donor_pool_per_class_and_epoch(self):
        features = torch.randn(64, 12, generator=torch.Generator().manual_seed(3))
        y = torch.arange(2).repeat_interleave(32)
        misses = torch.tensor([3, 2, 2, 1, 1, 1] + [0] * 26).repeat(2)
        margins = torch.arange(64).float()
        anchors, near, shuffled = training_pairs(features, y, misses, margins, 5, slots=5, neighbors=3)
        self.assertEqual(anchors.tolist(), [0, 1, 2, 3, 4, 32, 33, 34, 35, 36])
        self.assertTrue((near != shuffled).any())
        self.assertTrue((misses[near] == 0).all())
        self.assertFalse(torch.isin(near, anchors).any())
        self.assertTrue((y[anchors] == y[shuffled]).all())
        self.assertTrue((y[anchors] == y[near]).all())
        torch.testing.assert_close(near.sort(1).values, shuffled.sort(1).values)
        features = torch.nn.functional.normalize(features - features.mean(0))
        for i, anchor in enumerate(anchors):
            candidates = torch.where((y == y[anchor]) & (misses == 0))[0]
            best = candidates[(features[candidates] @ features[anchor]).topk(3).indices]
            self.assertTrue(torch.isin(near[:, i], best).all())
        with self.assertRaises(ValueError):
            training_pairs(features, y, misses, margins, 2, slots=2, neighbors=1)

    def test_priority_uses_mistakes_then_margin_within_class(self):
        y = torch.arange(3).repeat_interleave(20)
        rows = [dict(wrong_count=int(i % 20 >= 17), last_margin=i % 20)
                for i in range(len(y))]
        bins = difficulty_bins(y, rows)
        for part in bins.split(20):
            self.assertEqual(part.bincount().tolist(), [2] * 10)
            self.assertEqual(part[17:].tolist(), [0, 0, 1])
            self.assertEqual(part[0].item(), 1)
        replay = schedule(y, bins, epochs=5, count=4)
        self.assertTrue((y[replay] == y[replay[0]]).all())
        self.assertTrue(((bins[replay] < 2).sum(1) == 6).all())

    def test_bank_swap_keeps_reference_center(self):
        features = torch.randn(31, 7, generator=torch.Generator().manual_seed(9))
        labels = torch.arange(len(features))
        common = labels < 29
        masks = dict(common=common, original=labels < 30, context=labels != 29)
        tables = neighbor_table(features, features[29:], labels, masks)
        self.assertEqual(tables["original"][0, 0].item(), 29)
        self.assertEqual(tables["context"][1, 0].item(), 30)
        self.assertTrue((tables["common"] < 29).all())
        self.assertFalse((tables["context"] == 29).any())
