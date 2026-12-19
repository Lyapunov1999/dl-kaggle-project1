import math
import unittest

import torch

from benchmark_recipe import augment_view, consistency_loss


class BenchmarkRecipeTest(unittest.TestCase):
    def test_two_strong_views_are_independent_and_preserve_half_precision(self):
        sample = torch.linspace(-2, 2, 3 * 32 * 32).reshape(1, 3, 32, 32)
        inputs = sample.repeat(3, 1, 1, 1).half()
        original = inputs.clone()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(13)
            first = augment_view(inputs)
            second = augment_view(inputs)

        self.assertEqual(first.shape, inputs.shape)
        self.assertEqual(first.dtype, inputs.dtype)
        self.assertEqual(first.device, inputs.device)
        self.assertTrue(torch.isfinite(first).all())
        self.assertTrue(torch.equal(inputs, original))
        self.assertTrue(torch.equal(augment_view(inputs, severity=0), inputs))
        self.assertFalse(torch.equal(first[0], first[1]))
        self.assertFalse(torch.equal(first, second))

    def test_consistency_is_symmetric_and_trains_all_three_half_precision_views(self):
        first = torch.tensor([[4.0, -1.0, 0.0]], dtype=torch.float16, requires_grad=True)
        second = torch.tensor([[0.0, 3.0, -2.0]], dtype=torch.float16, requires_grad=True)
        third = torch.tensor([[-1.0, -2.0, 2.0]], dtype=torch.float16, requires_grad=True)

        loss = consistency_loss(first, second, third)
        self.assertEqual(loss.dtype, torch.float32)
        self.assertGreater(loss.item(), 0)
        self.assertLess(loss.item(), math.log(3))
        torch.testing.assert_close(loss, consistency_loss(third, first, second))
        self.assertAlmostEqual(consistency_loss(first, first, first).item(), 0, places=6)

        loss.backward()
        for logits in (first, second, third):
            self.assertIsNotNone(logits.grad)
            self.assertTrue(torch.isfinite(logits.grad).all())
            self.assertGreater(logits.grad.abs().sum().item(), 0)
