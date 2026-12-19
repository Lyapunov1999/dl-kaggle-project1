import unittest

import torch
from torch.nn import functional as F

from data import CLASS_NAMES
from fast_cifar import FastCifarResNet, augment_batch
from train_accuracy import animal_loss, build_model


class AirbenchVariantsTest(unittest.TestCase):
    def test_flip_override_preserves_other_augmentation_rng_and_sample_orientation(self):
        images = torch.arange(4 * 3 * 32 * 32).view(4, 3, 32, 32).float()
        flags = torch.tensor([True, False, True, False])
        order = torch.tensor([1, 2, 0, 3])
        first = augment_batch(images, cutout=0, translate=0, flip_mask=flags)
        second = augment_batch(images[order], cutout=0, translate=0, flip_mask=~flags[order])
        torch.testing.assert_close(first, torch.where(flags[:, None, None, None], images.flip(-1), images))
        torch.testing.assert_close(first[order].flip(-1), second)
        with torch.random.fork_rng(devices=[]):
            start = torch.get_rng_state()
            augment_batch(images)
            after = torch.get_rng_state()
            torch.set_rng_state(start)
            augment_batch(images, flip_mask=flags)
            self.assertTrue(torch.equal(torch.get_rng_state(), after))

    def test_pooling_retains_partial_windows_without_changing_the_weights(self):
        device = torch.device("cpu")
        widths = (8, 16, 24)
        baseline, count = build_model(widths, device)
        aligned, aligned_count = build_model(widths, device, pooling="ceil")
        self.assertEqual(count, aligned_count)
        aligned.load_state_dict(baseline.state_dict())

        # Negative responses at the boundary must not get replaced by zero padding.
        x = -torch.arange(1, 962, dtype=torch.float32).reshape(1, 1, 31, 31)
        old = baseline.stages[0].downsample[1](x)
        new = aligned.stages[0].downsample[1](x)
        torch.testing.assert_close(new[:, :, :15, :15], old)
        torch.testing.assert_close(new, F.max_pool2d(F.pad(x, (0, 1, 0, 1), mode="replicate"), 2))
        for model, sizes in ((baseline, [15, 7, 3]), (aligned, [16, 8, 4])):
            model.eval()
            with torch.no_grad():
                x = F.gelu(model.whitening(torch.zeros(2, 3, 32, 32)))
                for stage, size in zip(model.stages, sizes, strict=True):
                    x = stage(x)
                    self.assertEqual(x.shape[-2:], (size, size))
        with self.assertRaises(ValueError):
            FastCifarResNet(pooling="invalid")

    def test_animal_loss_only_updates_animal_logits_on_animal_rows(self):
        self.assertEqual(CLASS_NAMES[2:8], ("bird", "cat", "deer", "dog", "frog", "horse"))
        logits = torch.randn(10, 10, requires_grad=True)
        loss = animal_loss(logits, torch.arange(10))
        expected = F.cross_entropy(logits[2:8, 2:8], torch.arange(6), label_smoothing=0.1)
        torch.testing.assert_close(loss, expected * 0.6)
        loss.backward()
        allowed = torch.zeros_like(logits, dtype=torch.bool)
        allowed[2:8, 2:8] = True
        self.assertEqual(logits.grad[~allowed].count_nonzero().item(), 0)
        self.assertGreater(logits.grad[allowed].abs().sum().item(), 0)

    def test_vehicle_only_batch_has_zero_finite_loss_and_gradient(self):
        logits = torch.randn(4, 10, requires_grad=True)
        loss = animal_loss(logits, torch.tensor([0, 1, 8, 9]))
        self.assertEqual(loss.item(), 0)
        loss.backward()
        torch.testing.assert_close(logits.grad, torch.zeros_like(logits))
