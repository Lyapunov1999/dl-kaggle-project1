import unittest

import torch

from context_audit import border_features, class_bins, context_weights
from score_context import compare
from train_context import restyle
from train_distribution import replay_indices
from train_hard import stratified_folds


class ContextTest(unittest.TestCase):
    def test_paired_counts_use_same_examples_for_both_arms(self):
        y = torch.arange(10).repeat(2)
        before, after = y.clone(), y.clone()
        before[0] = 3
        after[1:3] = 4
        for name in ("weighted", "style"):
            scores = compare(y, y, {"control": before, name: after}, name, hard=(y == 0))
            self.assertEqual(scores["all"]["fixes"], 1)
            self.assertEqual(scores["all"]["breaks"], 2)
            self.assertEqual(scores["bottom20"]["breaks"], 1)
            self.assertEqual(scores["frozen_hard"][name]["correct"], 2)

    def test_replay_transfers_color_not_donor_geometry(self):
        x = torch.arange(32).byte().expand(2, 3, 32, 32).clone()
        donor = x.flip(-1) + 80
        expected = x + 56
        self.assertTrue(torch.equal(restyle(x, donor), expected))
        self.assertTrue(torch.equal(restyle(x, donor.flip(-1)), expected))
        self.assertTrue(torch.equal(restyle(x, donor, strength=0), x))
        self.assertEqual(restyle(torch.zeros_like(x), donor).dtype, torch.uint8)

    def test_probe_is_blind_to_interior(self):
        x = torch.randint(256, (8, 3, 32, 32), dtype=torch.uint8)
        changed = x.clone()
        changed[:, :, 4:-4, 4:-4] = 0
        self.assertTrue(torch.equal(border_features(x), border_features(changed)))
        changed[:, :, 0, :] = 0
        self.assertFalse(torch.equal(border_features(x), border_features(changed)))

    def test_deciles_are_conditional_on_true_class(self):
        labels = torch.tensor([0, 1] * 10)
        p = torch.linspace(.01, .20, 20)
        bins = class_bins(torch.stack([p, 1 - p], dim=1), labels)
        self.assertEqual(bins[::2].tolist(), list(range(10)))
        self.assertEqual(bins[1::2].tolist(), list(reversed(range(10))))

    def test_actual_epoch_mass_and_oof_coverage(self):
        y = torch.arange(10).repeat(4500)
        folds = stratified_folds(y, seed=2309)
        for k in range(3):
            self.assertEqual(y[folds == k].bincount().tolist(), [1500] * 10)
        draw = torch.cat((torch.arange(len(y)), replay_indices(y)))
        # Exercise unordered draws: float32 accumulation of 5,120 fractional
        # coefficients can drift outside the tolerance despite equal counts.
        bins = torch.empty_like(y)
        generator = torch.Generator().manual_seed(7)
        for k in range(10):
            bins[y == k] = torch.randperm(4500, generator=generator) // 450
        raw, w = context_weights(bins, y, draw)
        self.assertEqual((raw > 1).sum().item(), 13500)
        self.assertTrue(w[bins == 0].min() > w[bins == 1].max())
        self.assertTrue(w[bins == 1].min() > w[bins == 3].max())
        self.assertTrue(torch.allclose(torch.bincount(y[draw], weights=w[draw].double()),
                                       torch.full((10,), 5120., dtype=torch.double), rtol=0, atol=.02))


if __name__ == "__main__":
    unittest.main()
