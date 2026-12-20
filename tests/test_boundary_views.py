import unittest

import torch
from torch import nn

from boundary_views import choose_indices, choose_rivals, shift_toward_rival


class BoundaryViewsTest(unittest.TestCase):
    def test_rival_is_never_the_true_class(self):
        scores = torch.tensor([[2., 0., 1.], [1., 0., 3.], [1., 0., 3.]])
        y = torch.tensor([0, 1, 2])
        r = choose_rivals(scores, y, torch.tensor([1, 2, 2]), torch.tensor([True, False, False]))
        self.assertEqual(r.tolist(), [1, 2, 0])

    def test_balanced_selection_prioritizes_persistent_rivals_then_margin(self):
        y = torch.arange(2).repeat_interleave(4)
        stable = torch.tensor([0, 1, 0, 0, 1, 1, 0, 1], dtype=torch.bool)
        gap = torch.tensor([.9, .7, .3, .2, .3, .5, -.4, .7])
        self.assertEqual(choose_indices(y, stable, gap, 2).tolist(), [1, 3, 4, 5])
        with self.assertRaises(ValueError):
            choose_indices(y, stable, gap, 5)

    def test_perturbation_is_bounded_and_does_not_fit_reference(self):
        model = nn.Sequential(nn.Flatten(), nn.Linear(4, 2, bias=False))
        with torch.no_grad():
            model[1].weight.copy_(torch.tensor([[1., -1., 1., -1.], [-1., 1., -1., 1.]]))
        rgb = torch.tensor([[[[0., 250.], [127., 255.]]]])
        prior = rgb.clone()
        y = torch.tensor([0])
        new = shift_toward_rival(model, rgb, y, 1-y, 0., 1.)
        self.assertEqual(new.flatten().tolist(), [0., 252., 125., 255.])
        self.assertTrue(torch.equal(rgb, prior))
        self.assertIsNone(model[1].weight.grad)
        self.assertFalse(new.requires_grad)
