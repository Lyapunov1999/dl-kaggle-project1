import unittest

import torch

from hard_views import FAMILIES, combine, diagnostics, select, variants


class ViewTest(unittest.TestCase):
    def test_views_keep_shape_and_are_deterministic(self):
        x = torch.randn(2, 3, 32, 32)
        for name, count in FAMILIES.items():
            views = list(variants(x, name))
            self.assertEqual(len(views), count)
            for a, b in zip(views, variants(x, name), strict=True):
                self.assertEqual(a.shape, x.shape)
                self.assertTrue(torch.isfinite(a).all())
                torch.testing.assert_close(a, b)

    def test_selection_does_not_trade_overall_accuracy_for_hard_subset(self):
        base = torch.tensor([[0., 1.], [1., 0.], [1., 0.]])
        views = {"base": base, **{k: base[:, None].clone() for k in FAMILIES}}
        views["scale"] = torch.tensor([[[2., 0.]], [[0., 2.]], [[0., 2.]]])
        y = torch.zeros(3, dtype=torch.long)
        hard = torch.tensor([True, False, False])
        self.assertEqual(select(views, y, hard)[0], "base")
        views["shift"][0, 0] = torch.tensor([2., 0.])
        self.assertEqual(select(views, y, hard)[0], "shift")
        stats = diagnostics(views, combine(views, "shift"), y, hard)
        self.assertEqual(stats["hard_top2_promotions"], 1)
        self.assertEqual(stats["paired"]["hard"]["fixes"], 1)

    def test_average_families_not_number_of_views(self):
        views = {"base": torch.zeros(1, 2), **{
            k: torch.full((1, 2 * n, 2), float(i)) for i, (k, n) in enumerate(FAMILIES.items())
        }}
        torch.testing.assert_close(combine(views, "all"), torch.full((1, 2), .75))
