from pathlib import Path
import tempfile
import unittest

import torch

from blind_check import panel_ids, decode
from evidence_mix import blend, protection


class BlindCheckTest(unittest.TestCase):
    def test_all_hard_ids_and_only_disjoint_controls(self):
        y = torch.arange(10).repeat(100)
        hard = torch.arange(len(y)) < 386
        ids = panel_ids(hard, y, 620)
        self.assertEqual(len(ids), 512)
        self.assertEqual(len(set(ids)), 512)
        self.assertEqual(set(ids[:386]), set(range(386)))
        self.assertTrue(all(not hard[i] for i in ids[386:]))
        self.assertEqual(ids, panel_ids(hard, y, 620))

    def test_decode_uses_blind_order_and_rejects_shifted_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "answer.txt"
            path.write_text("01234567\n" * 64)
            order = list(reversed(range(512)))
            output = decode(path, order)
            self.assertEqual(output[511], 0)
            self.assertEqual(output[0], 7)
            path.write_text("012345678\n0123456\n" + "01234567\n" * 62)
            with self.assertRaises(ValueError):
                decode(path, order)


class EvidenceMixTest(unittest.TestCase):
    def test_positive_support_and_no_evidence_fallback(self):
        # A different channel peaks in each spatial cell, contributions 1 to 9.
        x = torch.eye(9).reshape(1, 9, 3, 3).repeat(2, 1, 1, 1)
        weight = torch.stack([torch.arange(1., 10.), -torch.ones(9)])
        mask = protection(x, torch.tensor([0, 1]), weight)
        self.assertEqual(mask.shape, (2, 1, 32, 32))
        self.assertEqual(mask[0, 0, 0, 0].item(), 0.)
        self.assertEqual(mask[0, 0, -1, -1].item(), 1.)
        self.assertTrue((mask[1] == 1).all())
        self.assertTrue(((mask >= 0) & (mask <= 1)).all())

    def test_only_unprotected_pixels_are_blended(self):
        x = torch.zeros(2, 3, 32, 32, dtype=torch.float16)
        donor = torch.ones_like(x)
        mask = torch.zeros(2, 1, 32, 32)
        mask[:, :, :16] = 1
        out = blend(x, donor, mask, .5)
        self.assertEqual(out.dtype, x.dtype)
        self.assertTrue((out[:, :, :16] == 0).all())
        self.assertTrue((out[:, :, 16:] == .5).all())
        self.assertTrue(torch.equal(blend(x, donor, mask, 0), x))
