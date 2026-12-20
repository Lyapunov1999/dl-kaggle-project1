import unittest

import torch

from frozen_hard import metric, vote_metrics
from mine_recent import hard_weights
from refine_hard import cohorts, contrast_rival, random_style, rival_targets, selection_key, sharpness_step


class RecentHardTest(unittest.TestCase):
    def test_validation_criteria_are_distinct_and_preserve_fit_gate(self):
        epochs = [(False, 2500, 3137, 120), (True, 2375, 3137, 33),
                  (True, 2357, 3135, 38), (True, 2358, 3132, 38)]
        self.assertEqual(max(range(4), key=lambda i: selection_key(*epochs[i][:3])), 1)
        self.assertEqual(max(range(4), key=lambda i: selection_key(*epochs[i])), 3)
        self.assertEqual(selection_key(*epochs[1][:3]), (True, 2375, 3137))

    def test_sam_restores_weights_and_bn_but_retains_second_gradient(self):
        model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.BatchNorm1d(4))
        x = torch.randn(10, 3)
        y = torch.randn(10, 4)
        (model(x) - y).square().mean().backward()
        state = {k: v.clone() for k, v in model.state_dict().items()}
        with sharpness_step(model, .05):
            delta = torch.cat([(p - state[n]).flatten() for n, p in model.named_parameters()])
            torch.testing.assert_close(delta.norm(), torch.tensor(.05))
            model.zero_grad(set_to_none=True)
            (model(x) - y).square().mean().backward()
            grad = model[0].weight.grad.clone()
        self.assertTrue(torch.equal(grad, model[0].weight.grad))
        for k, v in model.state_dict().items():
            self.assertTrue(torch.equal(v, state[k]))
        with self.assertRaisesRegex(RuntimeError, "abort"):
            with sharpness_step(model, .05):
                raise RuntimeError("abort")
        for k, v in model.state_dict().items():
            self.assertTrue(torch.equal(v, state[k]))

    def test_style_transforms_preserve_shape_and_rgb_range(self):
        mean = torch.tensor([.5, .45, .4]).view(1, 3, 1, 1)
        std = torch.full_like(mean, .25)
        rgb = torch.rand(32, 3, 32, 32)
        rgb[0].fill_(.2)
        output = random_style((rgb - mean) / std, mean, std) * std + mean
        self.assertEqual(output.shape, rgb.shape)
        self.assertTrue(((output >= -1e-6) & (output <= 1 + 1e-6)).all())

    def test_thresholds_use_integer_counts(self):
        for n, needed in ((386, 367), (3137, 2981), (225, 214), (14, 14)):
            self.assertTrue(metric(torch.arange(n) < needed)["meets_95"])
            self.assertFalse(metric(torch.arange(n) < needed - 1)["meets_95"])

    def test_weights_preserve_each_class_and_raise_repeated_errors(self):
        labels = torch.tensor([0, 0, 0, 1, 1, 1])
        weights = hard_weights(labels, torch.tensor([False, True, True] * 2),
                               torch.tensor([0, 0, 3, 0, 1, 2]), torch.tensor([0., 0., .5] * 2))
        torch.testing.assert_close(torch.bincount(labels, weights), torch.tensor([3., 3.]))
        self.assertGreater(weights[2], weights[1])
        self.assertGreater(weights[1], weights[0])

    def test_cohorts_do_not_drop_hard_examples_already_memorized(self):
        rows = [dict(clean_misses=0, oof_misses=3, extreme=1, crop_misses_of_18=4),
                dict(clean_misses=3, oof_misses=1, extreme=0, crop_misses_of_18=5)]
        masks = cohorts(rows)
        self.assertEqual(masks["training_hard"].tolist(), [True, False])
        self.assertEqual(masks["all_three"].tolist(), [False, True])
        self.assertEqual(masks["unstable"].tolist(), [False, True])

    def test_oracle_does_not_guess_an_unvoted_class(self):
        history = {"a": torch.tensor([0, 0]), "b": torch.tensor([0, 1])}
        first, second, oracle = vote_metrics(history, torch.tensor([1, 1]))
        self.assertEqual(first.tolist(), [0, 0])
        self.assertEqual(second.tolist(), [-1, 1])
        self.assertEqual(oracle.tolist(), [False, True])

    def test_rival_only_uses_repeated_wrong_labels(self):
        rows = [dict(pred12=a, pred15=b, pred18=c) for a, b, c in
                [(1, 1, 2), (1, 0, 0), (1, 2, 0), (2, 2, 2)]]
        labels = torch.zeros(4, dtype=torch.long)
        rivals, mask = rival_targets(rows, labels)
        self.assertEqual(mask.tolist(), [True, False, False, True])
        self.assertEqual(rivals[mask].tolist(), [1, 2])
        logits = torch.zeros(4, 10, requires_grad=True)
        contrast_rival(logits, labels, rivals, mask).sum().backward()
        self.assertTrue((logits.grad[~mask] == 0).all())
        self.assertTrue((logits.grad[mask, 0] < 0).all())
