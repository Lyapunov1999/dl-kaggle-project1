import unittest

import numpy as np
import torch

from refine_hard import mix_amplitude
from spectrum_probe import donor_pairs
from spectrum_study import amplitudes, diagnose


class SpectrumTest(unittest.TestCase):
    def test_donor_controls_use_identical_indices_across_models(self):
        labels = torch.arange(10).repeat_interleave(5)
        queries = torch.arange(10).repeat(13)
        same, other = donor_pairs(labels, queries, 111)
        self.assertTrue((labels[same] == queries).all())
        self.assertTrue((labels[other] != queries).all())
        torch.testing.assert_close(donor_pairs(labels, queries, 111), (same, other))

    def test_mixed_magnitude_original_phase_and_constant_means(self):
        gen = torch.Generator().manual_seed(343)
        x, donor = torch.randn(2, 8, 3, 32, 32, generator=gen)
        alpha = torch.rand(8, 1, 1, 1, generator=gen)
        mixed = mix_amplitude(x, donor, alpha)
        torch.testing.assert_close(x.mean((2, 3)), mixed.mean((2, 3)))
        src, dst, new = [torch.fft.rfft2(t) for t in (x, donor, mixed)]
        expected = torch.lerp(src.abs(), dst.abs(), alpha)
        expected[:, :, 0, 0] = src[:, :, 0, 0].abs()
        torch.testing.assert_close(new.abs(), expected, atol=4e-5, rtol=1e-5)
        torch.testing.assert_close(new, src / src.abs() * expected, atol=4e-5, rtol=1e-5)

    def test_unmixed_identity_and_constant_source(self):
        x = torch.randn(4, 3, 32, 32)
        uniform = torch.ones_like(x)
        torch.testing.assert_close(mix_amplitude(x, uniform, 0.), x)
        torch.testing.assert_close(mix_amplitude(uniform, x, .4), uniform)

    def test_diagnostic_is_blind_to_per_channel_shifts_and_flips(self):
        x = torch.rand(2, 3, 32, 32)
        torch.testing.assert_close(amplitudes(x), amplitudes(3. * x.flip(-1) + 5.), atol=3e-6, rtol=1e-5)

    def test_same_rival_count_excludes_correct_consensus(self):
        y = np.repeat(np.arange(10), 6)
        folds = np.arange(len(y)) % 3
        wrong = (y + 1) % 10
        scores = np.eye(10)[y] + .5 * np.eye(10)[wrong]
        votes = np.tile(y[:, None], (1, 3))
        votes[:4] = wrong[:4, None]
        result = diagnose(scores, y, folds, votes)
        self.assertEqual(result["stable_count"], 4)
        self.assertEqual(result["rival_hits"], 4)
