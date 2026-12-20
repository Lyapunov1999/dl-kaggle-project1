import unittest

import torch
from torch import nn

from residual_eval import select_scale
from residual_train import Residual, audit_state, distill, evidence, oof_weights, snapshot, weighted_ce


class ResidualTrainTests(unittest.TestCase):
    def test_all_classes_start_at_identity_and_receive_gradients(self):
        z = torch.arange(10).float().repeat(8, 1).requires_grad_(True)
        f = evidence(z, torch.randn(8, 10, 7))
        a, b = Residual(), Residual()
        self.assertNotEqual(a.embedding.weight.data_ptr(), b.embedding.weight.data_ptr())
        self.assertLessEqual(4846648 + sum(p.numel() for p in a.parameters()), 5000000)
        delta = a(z, f)
        self.assertEqual(delta.shape, (8, 10))
        self.assertTrue(torch.equal(z + delta, z))
        delta.retain_grad()
        loss = weighted_ce(z + delta, torch.zeros(8, dtype=torch.long), torch.ones(8))
        loss.backward()
        self.assertTrue((delta.grad[:, 0] < 0).all())  # truth originally last
        self.assertGreater(a.readout[-1].weight.grad.norm().item(), 0)
        self.assertGreater(z.grad.norm().item(), 0)
        self.assertTrue(all(p.grad is None for p in b.parameters()))

    def test_rank_weights_cover_every_label_including_outside_top_five(self):
        z = torch.zeros(10, 10)
        weights = oof_weights(z, torch.arange(10))
        self.assertEqual(weights.tolist(), [1.] + [2.] * 4 + [1.25] * 5)

    def test_kd_does_not_train_teacher(self):
        x = torch.randn(4, 10, requires_grad=True)
        teacher = torch.randn(4, 10, requires_grad=True)
        distill(x, teacher).backward()
        self.assertIsNone(teacher.grad)
        self.assertGreater(x.grad.norm().item(), 0)

    def test_bn_running_stats_and_affine_are_separate(self):
        model = nn.Sequential(nn.BatchNorm1d(3)).eval().requires_grad_(True)
        before = snapshot(model)
        torch.optim.SGD(model.parameters(), lr=.01).zero_grad()
        model(torch.ones(5, 3)).sum().backward()
        self.assertTrue((model[0].weight.grad != 0).all())
        audit_state(model, before)
        model[0].running_var.add_(1.)
        with self.assertRaises(ValueError):
            audit_state(model, before)

    def test_one_scale_for_all_seeds_protects_ordinary_correct_count(self):
        z = torch.tensor([[1., 0.], [0., 1.]])
        y = torch.tensor([0, 0])
        delta = torch.tensor([[0., 1.5], [2.1, 0.]])
        record = select_scale(z, [(z, delta)] * 3, y, torch.tensor([False, True]))
        self.assertTrue(record["passes_ordinary"])
        self.assertEqual(record["scale"], .5)


if __name__ == "__main__":
    unittest.main()
