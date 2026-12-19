import unittest

import torch

from external_shift import caption_class, exact_filter, nearest_pixels
from score_distribution import check_split
from train_distribution import replay_indices, select_clusters


class DistributionTest(unittest.TestCase):
    def test_subset_sum_preserves_groups_and_rejects_impossible_size(self):
        sizes = [5, 3, 8, 10, 12]
        selected = select_clusters(sizes, 16, torch.Generator().manual_seed(9))
        self.assertEqual(sum(sizes[i] for i in set(selected)), 16)
        with self.assertRaises(ValueError):
            select_clusters(sizes, 4, torch.Generator().manual_seed(9))

    def test_replay_is_balanced_distinct_and_does_not_select_extremes(self):
        labels = torch.arange(3).repeat_interleave(100)
        rarity = torch.arange(len(labels)).float()
        replay = replay_indices(labels, rarity, count=4)
        self.assertEqual(replay.tolist(), [97, 96, 95, 94, 197, 196, 195, 194, 297, 296, 295, 294])
        rand = replay_indices(labels, count=4)
        self.assertEqual(len(rand.unique()), 12)
        self.assertEqual(labels[rand].bincount().tolist(), [4, 4, 4])

    def test_partition_guards(self):
        old = dict(samples_sha256="s", labels_sha256="l", pixels_sha256="p", class_names=["class"],
                   test_ids=[4], train_ids=[1, 2], val_ids=[3])
        split = dict(old, train_ids=[1, 3], val_ids=[2], train_clusters=[0, 0], val_clusters=[1])
        check_split(split, old)
        for changed in (dict(test_ids=[2]), dict(val_ids=[1]), dict(val_clusters=[0]), dict(train_ids=[4, 3])):
            with self.assertRaises(ValueError):
                check_split(dict(split, **changed), old)

    def test_external_filter_removes_duplicates_reflections_and_detects_near_matches(self):
        images = torch.randint(10, 230, (5, 3, 32, 32), dtype=torch.uint8,
                               generator=torch.Generator().manual_seed(42))
        a, b, c, d, e = images
        external = torch.stack([a.flip(-1), b, c, c.flip(-1), d, d + 1, e])
        idx, removed = exact_filter(external, images[:1], images[1:2])
        self.assertEqual(removed, {"labeled": 1, "competition": 1, "self": 1})
        self.assertEqual(idx.tolist(), [2, 4, 5, 6])
        scores = nearest_pixels(external[idx], images[:1], images[1:2], "cpu")
        self.assertEqual((scores.amax(1) >= .95).tolist(), [False, False, True, False])

    def test_caption_consensus_requires_four_and_rejects_competing_mentions(self):
        self.assertEqual(caption_class(["Two dogs play."] * 4 + ["Running."]), 5)
        self.assertIsNone(caption_class(["Two dogs play."] * 3 + ["Running."] * 2))
        self.assertIsNone(caption_class(["A dog"] * 4 + ["a cat and dog"]))
        self.assertIsNone(caption_class(["dogwood tree"] * 5))
