import unittest

import torch

from trace_neighbors import describe, neighborhood
from refine_hard import neighbor_loss


class TraceNeighborsTest(unittest.TestCase):
    def test_soft_mass_excludes_self_and_unreliable_references(self):
        x = torch.tensor([[1., 0.], [1., 0.], [-1., 0.], [-1., 0.]], requires_grad=True)
        y = torch.tensor([0, 0, 1, 1])
        reliable = torch.tensor([False, True, True, True])
        loss = neighbor_loss(x, y, reliable, temperature=1.)
        self.assertAlmostEqual(loss[0].item(), torch.log1p(2 * torch.exp(torch.tensor(-2.))).item(), places=6)
        self.assertEqual(loss[1].item(), 0.)
        self.assertTrue((loss[2:] > 0).all())
        loss.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        empty = neighbor_loss(x, y, ~torch.ones_like(reliable))
        self.assertTrue((empty == 0).all())
        empty.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_neighbors_only_backpropagate_through_the_query(self):
        x = torch.tensor([[1., 1.], [1., 0.], [-1., 0.], [-1., -1.]], requires_grad=True)
        losses = neighbor_loss(x, torch.tensor([0, 0, 1, 1]), torch.ones(4, dtype=torch.bool), temperature=1.)
        losses[0].backward()
        self.assertGreater(x.grad[0].norm(), 0)
        self.assertTrue((x.grad[1:] == 0).all())

    def test_retrieves_before_comparing_labels_and_centers_on_bank(self):
        bank = torch.tensor([[1., 0.], [2., 0.], [0., 1.], [0., 2.], [-3., -3.]])
        y = torch.tensor([0, 0, 1, 2, 0])
        q = torch.tensor([[5., 0.], [0., 5.]])
        truth, rival = torch.tensor([2, 1]), torch.tensor([0, 2])
        result = neighborhood(bank, q, y, truth, rival, 2)
        self.assertEqual(result.tolist(), [[0, 2], [1, 1]])
        offset = torch.tensor([[17., -9.]])
        swapped = neighborhood(bank + offset, q + offset, y, rival, truth, 2)
        torch.testing.assert_close(swapped, result.flip(1))

    def test_ties_and_unrelated_classes_are_not_rival_leads(self):
        counts = torch.tensor([[2, 0], [0, 20], [8, 8], [4, 0], [0, 0]])
        result = describe(counts, torch.tensor([True, True, True, False, True]))
        self.assertEqual(result["more_true"], 1)
        self.assertEqual(result["rival_only"], 1)
        self.assertEqual(result["more_rival"], 1)
        self.assertEqual(result["no_true"], 2)
        self.assertEqual(result["true_neighbors"], 10)
