import unittest
import numpy as np

from fusion_bound import certificate, analyze


class FusionBoundTest(unittest.TestCase):
    def test_common_runner_up_beats_true_class_in_every_model(self):
        scores = np.array([[1., 2., 3., 0.], [1., 1.25, 0., 4.]])
        proof = certificate(scores, 0)
        self.assertEqual(proof["rival"], 1)
        self.assertEqual(proof["minimum_gap"], .25)

    def test_no_single_rival_but_convex_combination_certifies_exclusion(self):
        scores = np.array([[0., 3., -1.], [0., -1., 3.]])
        proof = certificate(scores, 0)
        weights = np.array(proof["rival_mixture"])
        self.assertAlmostEqual(weights.sum(), 1.)
        self.assertTrue((weights >= 0.).all())
        self.assertTrue((scores @ weights > scores[:, 0]).all())

    def test_recoverable_or_tied_rows_are_not_categorized_impossible(self):
        self.assertIsNone(certificate([[0, 1, -2], [0, -2, 1]], 0))
        self.assertIsNone(certificate([[0, 1, -1], [0, -1, 1]], 0))
        self.assertIsNone(certificate([[1, 1, 0], [1, 3, 2]], 0))
        with self.assertRaises(ValueError):
            certificate([[np.nan, 1., 0.]], 0)

    def test_logit_and_probability_support_need_not_match(self):
        scores = np.array([[[0., 1., -3.], [0., -3., 1.]]])
        result = analyze(scores, [0], [123])
        self.assertEqual(result["logits"]["upper_bound_count"], 1)
        self.assertEqual(result["probabilities"]["upper_bound_count"], 0)
