import unittest

import torch
from torch import nn

from train_muon import muon_step, split_parameters, whiten_update


class MuonTest(unittest.TestCase):
    def test_whitening_is_scale_invariant_for_both_shapes(self):
        for shape in ((6, 2, 3, 3), (12, 1, 3, 3)):
            g = torch.randn(*shape, generator=torch.Generator().manual_seed(4))
            update = whiten_update(g)
            self.assertEqual(update.shape, shape)
            self.assertTrue(update.isfinite().all())
            torch.testing.assert_close(update, whiten_update(8 * g))
            torch.testing.assert_close(whiten_update(torch.zeros_like(g)), torch.zeros_like(g))

    def test_velocity_and_normalization(self):
        p = nn.Parameter(torch.eye(3).view(3, 3, 1, 1) * 2.)
        p.grad = torch.ones_like(p)
        v = torch.zeros_like(p)
        muon_step([p], [v], 0.)
        torch.testing.assert_close(p.flatten(1), torch.eye(3))
        muon_step([p], [v], .1)
        torch.testing.assert_close(v, torch.full_like(p, 1.6))
        torch.testing.assert_close(p.flatten(1), torch.eye(3) - .1 * whiten_update(p.grad * 1.96).flatten(1))

    def test_groups_exclude_fixed_filters_and_bn_gains(self):
        model = nn.Sequential(nn.Conv2d(3, 24, 2),
                              *[nn.Sequential(nn.Conv2d(24, 24, 3, bias=False), nn.BatchNorm2d(24))
                                for _ in range(9)], nn.Linear(24, 10, bias=False), nn.Identity())
        model[0].weight.requires_grad_(False)
        for block in list(model)[1:10]:
            block[1].weight.requires_grad_(False)
        filters, sgd = split_parameters(model)
        self.assertEqual(len(filters), 9)
        self.assertEqual([len(params) for params, _ in sgd], [1, 9, 1])
        self.assertNotIn(model[0].weight, set(filters))
        self.assertIs(sgd[-1][0][0], model[-2].weight)
