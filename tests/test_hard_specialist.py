import unittest

import torch

from cross_panel import examples, inference, partitions
from hard_routing import route
from hard_specialist import choose, fit_head, review_only


class SpecialistTest(unittest.TestCase):
    def test_no_expert_can_select_its_own_errors(self):
        panels = list(partitions())
        self.assertEqual(len(panels), 56)
        self.assertEqual(len({tuple(e) for e, _ in panels}), 56)
        for experts, selectors in panels:
            self.assertEqual(set(experts) & set(selectors), set())
            self.assertEqual(sorted(experts + selectors), list(range(8)))

    def test_three_errors_required_and_only_other_three_can_score(self):
        z = torch.zeros(2, 8, 10)
        z[:, :, 0] = 1
        z[0, :3, 1] = 2
        z[1, :2, 1] = 2
        x, t, counts = examples(z, torch.zeros(2, dtype=torch.long))
        self.assertEqual(counts.tolist(), [10, 0])
        self.assertEqual(len(t), 10)
        self.assertTrue((x[:, 0, 0] == 1).all())
        self.assertTrue((x[:, 1, 0] == 0).all())

    def test_blind_predictions_do_not_depend_on_row_order(self):
        z = torch.randn(9, 8, 10, generator=torch.Generator().manual_seed(41))
        head = dict(weights=[.1] * 12, guarded=dict(cutoff=1.0))
        normal, reversed_rows = inference(z, head), inference(z.flip(0), head)
        for k, pred in normal.items():
            self.assertTrue(torch.equal(pred, reversed_rows[k].flip(0)))

    def test_conditional_veto_only_for_majority(self):
        z = torch.tensor([[5., 3., 2.]]).repeat(3, 1)
        votes = torch.tensor([[0, 0, 0, 1, 2], [0, 0, 1, 1, 2], [1, 1, 1, 0, 2]])
        self.assertEqual(review_only(z, votes).tolist(), [1, 0, 0])

    def test_triage_caps_changes_and_uses_smallest_gap(self):
        z = torch.tensor([[3., 0.], [1., 1.1], [1., 2.], [0., 4.]])
        alt = z.argmin(1)
        pred, routed = route(z, alt, .25)
        self.assertEqual(routed.tolist(), [False, True, False, False])
        self.assertEqual(pred.tolist(), [0, 0, 1, 1])
        self.assertTrue(torch.equal(pred, choose(z, -z, .25)))
        with self.assertRaises(ValueError):
            route(z, alt, 1.1)

    def test_fitted_head_can_recover_alternative(self):
        x = torch.tensor([[[0.], [1.]], [[1.], [0.]]])
        y = torch.tensor([1, 0])
        w = fit_head(x, y, .1)
        self.assertTrue(torch.equal((x @ w).argmax(1), y))


if __name__ == "__main__":
    unittest.main()
