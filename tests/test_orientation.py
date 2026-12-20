import unittest

import torch
from torch import nn
from torch.nn import functional as F

from orientation import auxiliary_batch_stats, rotation_batch, rotation_scores


class OrientationTest(unittest.TestCase):
    def test_turns_match_labels_and_reuse_exact_pixels(self):
        pixels = torch.arange(2 * 3 * 16).reshape(2, 3, 4, 4)
        images, y = rotation_batch(pixels)
        self.assertEqual(y.tolist(), [0, 0, 1, 1, 2, 2, 3, 3])
        for k in range(4):
            self.assertTrue(torch.equal(images[y == k].rot90(-k, (2, 3)), pixels))

    def test_joint_backprop_without_second_bn_update(self):
        trunk = nn.Sequential(nn.Conv2d(3, 256, 1), nn.BatchNorm2d(256), nn.GELU())
        inputs = torch.randn(4, 3, 7, 7)
        clean_loss = trunk(inputs).square().mean()
        buffer_state = {k: b.clone() for k, b in trunk.named_buffers()}
        rotated, y = rotation_batch(inputs)
        with auxiliary_batch_stats(trunk):
            scores = rotation_scores(trunk(rotated))
        self.assertEqual(scores.shape, (16, 4))
        self.assertTrue(trunk[1].track_running_stats)
        for name, buf in trunk.named_buffers():
            self.assertTrue(torch.equal(buf, buffer_state[name]))
        aux_loss = F.cross_entropy(scores, y)
        grad = torch.autograd.grad(aux_loss, trunk[0].weight, retain_graph=True)[0]
        self.assertTrue(grad.isfinite().all() and grad.norm() > 0)
        (clean_loss + aux_loss).backward()
        self.assertTrue(torch.isfinite(trunk[0].weight.grad).all())

    def test_no_bn_state_leaks_on_exception(self):
        trunk = nn.Sequential(nn.BatchNorm2d(4), nn.BatchNorm2d(4, track_running_stats=False))
        with self.assertRaisesRegex(RuntimeError, "test"):
            with auxiliary_batch_stats(trunk):
                raise RuntimeError("test")
        self.assertTrue(trunk[0].track_running_stats)
        self.assertFalse(trunk[1].track_running_stats)
        with self.assertRaises(ValueError):
            with auxiliary_batch_stats(trunk.eval()):
                pass
