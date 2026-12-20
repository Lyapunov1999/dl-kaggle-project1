import unittest

import torch
from torch.nn import functional as F

from refine_hard import spatial_challenge
from spatial_probe import ablations


class ChallengeTest(unittest.TestCase):
    def test_all_deletions_handle_ties(self):
        x = torch.randint(-2, 3, (16, 5, 3, 3)).float()
        result = ablations(x)
        for i in range(9):
            expected = x.flatten(2)[:, :, torch.arange(9) != i].amax(2)
            torch.testing.assert_close(result[:, i], expected)

    def test_matches_exhaustive_single_cell_deletion(self):
        gen = torch.Generator().manual_seed(2026)
        x = torch.randn(18, 32, 3, 3, generator=gen, requires_grad=True)
        w = torch.randn(10, 32, generator=gen)
        logits = F.linear(x.amax((2, 3)), w) / 9
        truth, rival = logits.topk(2, dim=1).indices.T
        masked, active = spatial_challenge(x, w, truth, logits)
        brute = []
        for position in range(9):
            kept = x.flatten(2)[:, :, torch.arange(9) != position].amax(2)
            brute.append(((w[truth] - w[rival]) * kept).sum(1))
        gaps = torch.stack(brute).amin(0)
        self.assertTrue(active.any())
        torch.testing.assert_close((masked * (w[truth] - w[rival])).sum(1), gaps)
        masked.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertEqual(int((x.grad != 0).sum()), 18 * 32)

    def test_skip_wrong_predictions_and_tied_maxima(self):
        x = torch.tensor([[[[1., 2.], [1., 2.]]], [[[1., 3.], [1., 2.]]]])
        w = torch.tensor([[1.], [-1.]])
        scores = F.linear(x.amax((2, 3)), w)
        masked, active = spatial_challenge(x, w, torch.tensor([0, 1]), scores)
        self.assertFalse(active.any())
        self.assertTrue(torch.isfinite(masked).all())

    def test_gradient_moves_to_other_position(self):
        x = torch.tensor([[[[1., 5.], [2., 4.]]]], requires_grad=True)
        w = torch.tensor([[1.], [0.]])
        muted, active = spatial_challenge(x, w, torch.tensor([0]), torch.tensor([[5., 0.]]))
        self.assertTrue(active.item())
        muted.sum().backward()
        self.assertEqual(x.grad.flatten().tolist(), [0., 0., 0., 1.])
