import unittest

import torch
from torch.nn import functional as F

from paired_teacher import soft_loss


class DistillSameViewTest(unittest.TestCase):
    def test_zero_one_two_correct_teachers(self):
        labels = torch.tensor([0, 1, 1])
        a = torch.tensor([[1., 2.], [1., 2.], [-1., 3.]], requires_grad=True)
        b = torch.tensor([[0., 5.], [7., -1.], [0., 1.]], requires_grad=True)
        student = torch.zeros(3, 2, requires_grad=True)
        loss, counts = soft_loss(student, [a, b], labels)
        self.assertEqual(counts.tolist(), [0, 1, 2])
        self.assertEqual(loss[0].item(), 0.)
        pa = (a.detach() / 2).softmax(1)
        pb = (b.detach() / 2).softmax(1)
        expected = torch.stack((pa[1], (pa[2] + pb[2]) / 2))
        torch.testing.assert_close(loss[1:], 4 * F.kl_div(
            (student[1:] / 2).log_softmax(1), expected, reduction="none").sum(1))
        loss.sum().backward()
        self.assertIsNone(a.grad)
        self.assertIsNone(b.grad)
        self.assertTrue((student.grad[0] == 0).all())
        self.assertTrue((student.grad[1:, 1] < 0).all())

    def test_teacher_order_has_no_effect(self):
        a, b, x = torch.randn(3, 25, 10)
        labels = torch.arange(25) % 10
        torch.testing.assert_close(soft_loss(x, [a, b], labels), soft_loss(x, [b, a], labels))
