import unittest

import torch

from refine_hard import class_contrast
from related_train import find_groups, relative_loss, replay_weights


class RelatedTrainTest(unittest.TestCase):
    def test_contrastive_no_positive_and_singleton(self):
        for n in (1, 3):
            x = torch.randn(n, 8, requires_grad=True)
            losses = class_contrast(x, torch.arange(n))
            self.assertTrue((losses == 0).all())
            losses.sum().backward()
            self.assertTrue(torch.isfinite(x.grad).all())

    def test_contrastive_rewards_same_class_features(self):
        features = torch.tensor([[1., 0.], [1., 0.], [0., 1.], [0., 1.]], requires_grad=True)
        good = class_contrast(features, torch.tensor([0, 0, 1, 1]))
        bad = class_contrast(features, torch.tensor([0, 1, 0, 1]))
        self.assertTrue((good < bad).all())
        bad.mean().backward()
        self.assertTrue(torch.isfinite(features.grad).all())
        self.assertLess(relative_loss(features[[0, 0, 1, 2]]).item(), relative_loss(features[[0, 2, 3, 1]]).item())

    def test_selects_reliable_neighbors_only_and_balances_repeats(self):
        labels = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
        votes = labels[:, None].repeat(1, 3)
        votes[0] = 1
        votes[1] = 1
        votes[4] = torch.tensor([0, 0, 1])
        features = torch.randn(8, 5, generator=torch.Generator().manual_seed(91))
        groups = find_groups(features, labels, votes)
        self.assertEqual(groups[:, 0].tolist(), [0, 1])
        for a, b, c, d in groups.tolist():
            self.assertEqual({b, c}, {2, 3})
            self.assertIn(d, [5, 6, 7])
        base, extra = replay_weights(torch.ones(len(labels)), labels, groups)
        mass = base + groups.flatten().bincount(minlength=len(labels)) * extra
        torch.testing.assert_close(torch.bincount(labels, mass), torch.tensor([8., 8.]))
        self.assertAlmostEqual(float(extra[2] * 2), float(base[2]))
