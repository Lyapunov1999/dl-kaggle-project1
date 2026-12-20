import unittest

import torch

from shake26 import Shake26, ShakeBlock, ShakeMix, ShiftedProjection


class ShakeTest(unittest.TestCase):
    def test_independent_per_image_forward_and_backward(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(67)
            state = torch.get_rng_state()
            first = torch.ones(8, 3, 2, 2, requires_grad=True)
            second = torch.zeros_like(first, requires_grad=True)
            upstream = torch.arange(1, first.numel() + 1).view_as(first).float()
            mixed = ShakeMix.apply(first, second)
            mixed.backward(upstream)
            torch.set_rng_state(state)
            alpha, beta = (torch.rand(8, 1, 1, 1) for _ in range(2))
            torch.testing.assert_close(mixed, alpha.expand_as(mixed))
            torch.testing.assert_close(first.grad, beta * upstream)
            torch.testing.assert_close(second.grad, (1 - beta) * upstream)

    def test_eval_averages_paths_and_preserves_signed_identity(self):
        block = ShakeBlock(4, 4, 1).eval()
        x = torch.randn(3, 4, 5, 5)
        with torch.no_grad():
            expected = x + 0.5 * (block.branch1(x.relu()) + block.branch2(x.relu()))
            rng = torch.get_rng_state()
            torch.testing.assert_close(block(x), expected)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_shift_right_down_then_subsample_including_first_widening(self):
        x = torch.arange(1.0, 17.0).reshape(1, 1, 4, 4)
        shifted = torch.zeros_like(x)
        shifted[:, :, 1:, 1:] = x[:, :, :-1, :-1]
        for stride in (1, 2):
            projection = ShiftedProjection(1, 2, stride).eval()
            with torch.no_grad():
                projection.direct.weight.fill_(1)
                projection.shifted.weight.fill_(2)
                expected = torch.cat((x, 2 * shifted), 1)[:, :, ::stride, ::stride]
                torch.testing.assert_close(projection(x), projection.norm(expected))

    def test_stage_sizes_parameter_budget_and_logits(self):
        with torch.no_grad():
            for width, expected in ((32, 2_923_162), (40, 4_561_354)):
                model = Shake26(width).eval().to(memory_format=torch.channels_last)
                self.assertEqual(sum(p.numel() for p in model.parameters()), expected)
                self.assertLessEqual(expected, 5_000_000)
                x = torch.randn(2, 3, 32, 32).contiguous(memory_format=torch.channels_last)
                features = model.stem(x)
                for index, stage in enumerate(model.stages):
                    self.assertEqual(len(stage), 4)
                    features = stage(features)
                    size = 32 >> index
                    self.assertEqual(features.shape, (2, width << index, size, size))
                logits = model(x)
                self.assertEqual(logits.shape, (2, 10))
                torch.testing.assert_close(logits, model.classifier(features.relu().mean((2, 3))))
        with self.assertRaises(ValueError):
            Shake26(96)
