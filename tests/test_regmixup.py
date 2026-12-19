import unittest

import torch
from torch.nn import functional as F

from audit_generalization import disagreement
from probe_pooling import transport_scores
from regmixup import paired_loss


class GeneralizationTest(unittest.TestCase):
    def test_regmixup_matches_soft_targets_and_gradient(self):
        logits = torch.randn(6, 4, requires_grad=True)
        labels = torch.tensor([1, 3, 0])
        order = torch.tensor([1, 2, 0])
        targets = F.one_hot(labels, num_classes=4).float()
        mixed = .35 * targets + .65 * targets[order]
        expected = F.cross_entropy(logits, torch.cat((targets, mixed)),
                                   label_smoothing=.2, reduction="sum") / 2
        actual = paired_loss(logits, labels, order, .35, .2)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual, logits), torch.autograd.grad(expected, logits))

    def test_duplicate_views_do_not_double_update_scale(self):
        scores = torch.randn(4, 10)
        labels = torch.tensor([0, 7, 1, 4])
        loss = paired_loss(scores.repeat(2, 1), labels, torch.arange(4), .5, .2)
        torch.testing.assert_close(loss, F.cross_entropy(scores, labels, label_smoothing=.2, reduction="sum"))

    def test_disagreement_is_per_image_not_per_pair(self):
        votes = {"a": torch.tensor([1, 0, 2]), "b": torch.tensor([1, 1, 2]),
                 "c": torch.tensor([1, 2, 3])}
        self.assertEqual(disagreement(votes).tolist(), [False, True, True])

    def test_one_proxy_reduces_to_average_pooling(self):
        features = torch.randn(5, 9, 16)
        proxies = torch.randn(10, 1, 16)
        torch.testing.assert_close(transport_scores(features, proxies),
                                   F.linear(features.mean(1), proxies[:, 0]))

    def test_proxy_matching_is_invariant_to_spatial_permutation(self):
        features = torch.randn(3, 9, 16)
        proxies = torch.randn(10, 4, 16, requires_grad=True)
        scores = transport_scores(features, proxies)
        torch.testing.assert_close(scores, transport_scores(features.flip(1), proxies.flip(1)))
        scores.sum().backward()
        self.assertTrue(torch.isfinite(proxies.grad).all())
