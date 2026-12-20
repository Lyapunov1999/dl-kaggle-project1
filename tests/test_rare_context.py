import unittest

import torch

from rare_context import scene_views, schedule
from train_distribution import replay_indices


class RareReplayTest(unittest.TestCase):
    def test_schedule_tracks_slots_and_refreshes_without_duplicates(self):
        y = torch.arange(3).repeat(100)
        bins = torch.arange(len(y)) // 30
        draws = schedule(y, bins, 3, count=16)
        slots = replay_indices(y, count=16)
        self.assertTrue(torch.equal(draws, schedule(y, bins, 3, count=16)))
        self.assertFalse(torch.equal(draws[0], draws[1]))
        for draw in draws:
            self.assertEqual(len(draw.unique()), 48)
            self.assertTrue(torch.equal(y[draw], y[slots]))
            self.assertEqual(y[draw[bins[draw] < 2]].bincount().tolist(), [8] * 3)

    def test_cannot_silently_fill_missing_strata_with_repeats(self):
        y = torch.arange(2).repeat(32)
        with self.assertRaises(ValueError):
            schedule(y, torch.zeros_like(y), 2, count=8)

    def test_view_seed_bounds_and_donor_spatial_independence(self):
        x = torch.rand(6, 3, 32, 32, generator=torch.Generator().manual_seed(8))
        x[0] = .5
        donor = x.roll(1, 0)
        def views(d, seed=1):
            return scene_views(x, d, torch.Generator().manual_seed(seed))

        result = views(donor)
        self.assertEqual(result.shape, x.shape)
        self.assertTrue(((result >= 0) & (result <= 1)).all())
        self.assertTrue(torch.allclose(result, views(donor.flip(-1)), atol=1e-6))
        self.assertFalse(torch.allclose(result, views(donor, 2)))
        self.assertLess(result[0].std((1, 2)).max().item(), 1e-6)


if __name__ == "__main__":
    unittest.main()
