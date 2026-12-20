import hashlib
import json
import unittest

import numpy as np
from PIL import Image, ImageEnhance, ImageOps
import torch

import paired_augment as aa
from fast_cifar import augment_batch


def pil_reference(image, name, level, sign):
    """Independent scalar reference with the authors' CIFAR magnitude rules."""
    if name == "Rotate":
        return image.rotate(sign * int(level * 30 / 10))
    if name in ("TranslateX", "TranslateY", "ShearY"):
        delta = sign * level
        transform = {
            "TranslateX": (1, 0, delta, 0, 1, 0),
            "TranslateY": (1, 0, 0, 0, 1, delta),
            "ShearY": (1, 0, 0, delta * .3 / 10, 1, 0),
        }[name]
        return image.transform(image.size, Image.Transform.AFFINE, transform)
    if name in ("Brightness", "Contrast", "Color", "Sharpness"):
        return getattr(ImageEnhance, name)(image).enhance(level * 1.8 / 10 + .1)
    operation = {
        "Equalize": ImageOps.equalize,
        "AutoContrast": ImageOps.autocontrast,
        "Invert": ImageOps.invert,
        "Solarize": lambda x: ImageOps.solarize(x, 256 - int(level * 256 / 10)),
        "Posterize": lambda x: ImageOps.posterize(x, 4 - int(level * 4 / 10)),
    }[name]
    return operation(image.convert("RGB")).convert("RGBA")


class PairedAugmentTest(unittest.TestCase):
    def test_all_25_policies_against_pil(self):
        self.assertEqual(len(aa.POLICIES), 25)
        # Pin the table independently of the analytical tests below. Null
        # means the operation has no magnitude, as in torchvision 0.26.
        encoded = json.dumps(aa.POLICIES, separators=(",", ":")).encode()
        self.assertEqual(hashlib.sha256(encoded).hexdigest(),
                         "03e504730a363e6100155a789a5caee7096ba536c127ba7f0d1bf0c539e4a2ea")
        fixtures = np.random.default_rng(111).integers(0, 256, size=(50, 32, 32, 3), dtype=np.uint8)
        constants = aa._constants(torch.device("cpu"), aa._MEAN, aa._STD)
        _, _, mean, std = constants
        x = (torch.from_numpy(fixtures).permute(0, 3, 1, 2) / 255 - mean) / std
        signs = torch.arange(len(x)) // 25 * 10
        draws = torch.stack((torch.arange(len(x)), signs, signs))
        actual = aa._transform(x, draws, constants)
        for i, fixture in enumerate(fixtures):
            image = Image.fromarray(fixture).convert("RGBA")
            for name, probability, level in aa.POLICIES[i % 25]:
                if probability > 0:
                    image = pil_reference(image, name, level, 1 if i >= 25 else -1)
            rgba = torch.from_numpy(np.array(image)).permute(2, 0, 1)
            expected = ((rgba[:3] / 255 - mean[0]) / std[0]) * (rgba[3:] != 0)
            # Allow a one-level difference in PIL float-to-byte rounding.
            torch.testing.assert_close(actual[i], expected, atol=1.01 / (255 * min(aa._STD)), rtol=0)

    def test_skipped_policy_preserves_normalized_padding(self):
        x = torch.zeros((3, 3, 32, 32))
        constants = aa._constants(x.device, aa._MEAN, aa._STD)
        # The first operation of sub-policy 0 has p=.1; the second has p=.2.
        draws = torch.tensor([[0, 0, 0], [1, 0, 9], [2, 2, 9]])
        actual = aa._transform(x, draws, constants)
        self.assertTrue(torch.equal(actual[[0, 2]], x[[0, 2]]))
        self.assertFalse(torch.equal(actual[1], x[1]))

    def test_independent_rng_and_batch_lifetime(self):
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            dtype = torch.float16 if device == "cuda" else torch.float32
            x = torch.linspace(-1, 1, 3072, device=device, dtype=dtype).view(1, 3, 32, 32)
            x = x.expand(27, -1, -1, -1)
            original = x.clone()
            rng = torch.cuda.get_rng_state if device == "cuda" else torch.get_rng_state
            before = rng()
            y = aa.autoaugment(x, 123)
            ref = y.clone()
            self.assertFalse(torch.equal(y, aa.autoaugment(x, 124)))
            self.assertTrue(torch.equal(before, rng()))
            self.assertTrue(torch.equal(x, original))
            self.assertTrue(torch.equal(y, ref))
            self.assertTrue(torch.equal(y, aa.autoaugment(x, 123)))
            self.assertFalse(torch.equal(y, y[:1].expand_as(y)))
            self.assertTrue(y.is_contiguous(memory_format=torch.channels_last))
            self.assertEqual(y.dtype, dtype)
            self.assertTrue(torch.isfinite(y).all())

    def test_flat_histogram_keeps_constant_channels(self):
        rgb = torch.full((2, 3, 32, 32), 31.)
        high = rgb.amax((2, 3), keepdim=True)
        self.assertTrue(torch.equal(aa._equalize(rgb, high), rgb))

    def test_fast_pair_shares_crop_flip_and_cutout(self):
        x = torch.linspace(.1, 1., 8 * 3072).reshape(8, 3, 32, 32)
        observed = []

        def policy(batch):
            observed.append(batch.clone())
            return aa.autoaugment(batch, 42)

        with torch.random.fork_rng(devices=[]):
            start = torch.get_rng_state()
            base = augment_batch(x, cutout=10)
            end = torch.get_rng_state()
            torch.set_rng_state(start)
            changed = augment_batch(x, cutout=10, before_cutout=policy)
            self.assertTrue(torch.equal(end, torch.get_rng_state()))
            torch.set_rng_state(start)
            self.assertTrue(torch.equal(observed[0], augment_batch(x, cutout=0)))
        self.assertEqual((base == 0).sum().item(), len(x) * 3 * 10**2)
        self.assertTrue((changed[base == 0] == 0).all())


if __name__ == "__main__":
    unittest.main()
