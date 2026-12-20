import unittest

import torch
from torch import nn

from candidate_features import FEATURES, forward, project, snapshot, unchanged
from candidate_heads import CandidateHead, active_gate, candidates, objective


class HeadTest(unittest.TestCase):
    def test_unknown_targets_are_ignored_exactly(self):
        ids = torch.tensor([[2, 4, 5], [1, 3, 5], [3, 5, 1]])
        truth = torch.tensor([2, 5, 8])
        for name in ["ce", "pair", "joint"]:
            logits = torch.zeros(3, 3, requires_grad=True)
            loss = objective(logits, ids, truth, name)
            self.assertTrue(torch.equal(loss, objective(logits[:2], ids[:2], truth[:2], name)))
            loss.backward()
            self.assertTrue((logits.grad[-1] == 0).all())
            self.assertLess(logits.grad[0, 0].item(), 0)
            self.assertLess(logits.grad[1, 2].item(), 0)
            self.assertEqual(objective(logits[2:], ids[2:], truth[2:], name).item(), 0)

    def test_stable_ties_and_independent_residual_heads(self):
        heads = [CandidateHead(k).eval() for k in [2, 3, 5]]
        self.assertEqual(len({h.class_id.weight.data_ptr() for h in heads}), 3)
        z = torch.tensor([[1., 1., 2., 3., 1., 1., 1., 1., 1., 1.]])
        for head in heads:
            f = torch.randn(1, 10, len(FEATURES))
            ids = candidates(z, head.k)
            self.assertEqual(ids.tolist(), [[3, 2, 0, 1, 4][:head.k]])
            self.assertTrue(torch.equal(head(z, f), z.gather(1, ids)))
            self.assertLess(sum(p.numel() for p in head.parameters()), 153352)

    def test_channel_permutation_does_not_change_projected_evidence(self):
        mid = torch.randn(4, 6, 7, 7)
        last = torch.randn(4, 8, 3, 3)
        w = torch.randn(10, 8)
        bank = [(torch.randn(n), torch.randn(10, n)) for n in (6, 8)]
        a = project(mid, last, w, 1 / 9, bank)
        permuted = [(mu.flip(0), p.flip(1)) for mu, p in bank]
        b = project(mid.flip(1), last.flip(1), w.flip(1), 1 / 9, permuted)
        torch.testing.assert_close(a, b)

    def test_frozen_bn_and_prediction_parity(self):
        net = nn.Sequential(nn.Conv2d(3, 4, 1), nn.BatchNorm2d(4), nn.ReLU(), nn.AdaptiveAvgPool2d(7),
                            nn.AdaptiveMaxPool2d(3), nn.MaxPool2d(3), nn.Flatten(), nn.Linear(4, 10, bias=False),
                            nn.Identity()).eval().requires_grad_(False)
        net[8].scale = 1.
        x = torch.randn(6, 3, 32, 32)
        bank = [(torch.randn(4), torch.randn(10, 4))] * 2
        saved = snapshot(net)
        z, features, _ = forward(net, x, bank)
        self.assertTrue(torch.equal(z, forward(net, x)))
        self.assertEqual(features.shape, (6, 10, len(FEATURES)))
        unchanged(net, saved)
        net[1].running_mean.add_(.05)
        with self.assertRaises(ValueError):
            unchanged(net, saved)

    def test_active_operating_point_excludes_off_and_always_on(self):
        rows = [dict(cutoff=g, correct=n, hard=0, breaks=1)
                for g, n in zip([-1., .2, .5, 100.], [10, 7, 8, 9])]
        self.assertEqual(active_gate({"gates": rows})["cutoff"], .5)


if __name__ == "__main__":
    unittest.main()
