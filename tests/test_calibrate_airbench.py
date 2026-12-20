import unittest

import torch

from calibrate_airbench import fit_map, switch_check


class CalibrationTest(unittest.TestCase):
    def test_switch_does_not_know_which_queries_were_errors(self):
        y = torch.tensor([0, 0, 1, 2])
        earlier = torch.tensor([[0., 1., 0.], [1., 0., 0.], [0., 1., 0.], [0., 1., 0.]])
        latest = torch.tensor([[.94, 1., 0.], [1., .93, 0.], [0., 1., 0.], [.98, 1., 0.]])
        rows = switch_check(torch.stack([earlier, earlier, latest]), y)
        row = next(r for r in rows if r["snapshot"] == 2 and r["threshold"] == .1)
        self.assertEqual((row["switches"], row["net"], row["net_proxy"]), (3, 0, 1))

    def test_folding_preserves_predictions_and_common_offset(self):
        generator = torch.Generator().manual_seed(6)
        y = torch.arange(3).repeat(80)
        z = torch.randn(3, len(y), 3, generator=generator) + torch.eye(3)[y] * 1.1
        transform, scale = fit_map(z, y, 2.)
        self.assertGreater(scale, 0)
        self.assertFalse(transform.requires_grad)
        torch.testing.assert_close(transform.sum(1), torch.ones(3))
        x = torch.randn(8, 7, generator=generator)
        head = torch.randn(3, 7, generator=generator)
        projected = (x @ head.T) @ transform.T
        torch.testing.assert_close(x @ (transform @ head).T, projected)
        torch.testing.assert_close((x @ head.T + 3) @ transform.T, projected + 3)
        for factor in (.5, float("nan")):
            with self.assertRaises(ValueError):
                fit_map(z, y, factor)
