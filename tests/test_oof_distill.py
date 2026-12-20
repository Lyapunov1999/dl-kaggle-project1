import unittest
from unittest.mock import patch

import torch

from oof_distill import alternatives, bias_prior, debiased_loss, non_target_kl, teacher_targets
from train_hard import stratified_folds


class DistillTest(unittest.TestCase):
    def test_centered_prior_capped_and_immune_to_common_offsets(self):
        logits = torch.tensor([[[8., 7., -4.]], [[12., 9., 0.]]], requires_grad=True)
        priors = bias_prior(logits)
        self.assertFalse(priors.requires_grad)
        torch.testing.assert_close(priors, torch.tensor([[0., -2., -4.]]))
        torch.testing.assert_close(priors, bias_prior(logits + 7))

    def test_training_prior_increases_push_against_wrong_answer(self):
        scores = torch.zeros(3, 2, requires_grad=True)
        labels = torch.zeros(3, dtype=torch.long)
        prior = torch.tensor([[0., -2.], [0., 0.], [-2., 0.]], requires_grad=True)
        loss = debiased_loss(scores, labels, prior, .8)
        loss.sum().backward()
        self.assertIsNone(prior.grad)
        self.assertGreater(float(scores.grad[2, 1]), float(scores.grad[1, 1]))
        self.assertLess(float(scores.grad[0, 1]), float(scores.grad[1, 1]))
        expected = torch.nn.functional.cross_entropy(scores, labels, label_smoothing=.12, reduction="none")
        torch.testing.assert_close(debiased_loss(scores, labels, prior, 0.), expected)

    def test_masks_true_class_even_when_teacher_is_wrong(self):
        logits = torch.tensor([[2., 5., 1.], [1., 4., 8.], [3., 8., 4.]], requires_grad=True)
        labels = torch.arange(3)
        expected = torch.tensor([[5., 1.], [1., 8.], [3., 8.]])
        torch.testing.assert_close(alternatives(logits, labels), expected)
        teacher = torch.full((3, 2), .5)
        loss = non_target_kl(logits, labels, teacher, 2.)
        loss.sum().backward()
        self.assertTrue(torch.equal(logits.grad.diagonal(), torch.zeros(3)))
        self.assertTrue(torch.isfinite(loss).all())
        torch.testing.assert_close(non_target_kl(logits, labels, (expected / 2).softmax(1), 2.),
                                   torch.zeros(3), atol=1e-6, rtol=1e-5)

    def test_scatter_fold_predictions_and_reject_misalignment(self):
        y = torch.arange(10).repeat_interleave(3)
        folds = stratified_folds(y)
        logits = torch.randn(3, len(y), 10, generator=torch.Generator().manual_seed(99))
        records = [dict(fold=int(folds[i]), true_label=int(y[i]),
                        pred12=a, pred15=b, pred18=c)
                   for i, (a, b, c) in enumerate(logits.argmax(2).T.tolist())]
        chunks = []
        for k in range(3):
            ix = (folds == k).nonzero().flatten()
            chunks.append(dict(indices=ix, logits=logits[:, ix],
                               config=dict(split_sha256="test", seed=2026+k, variant="96-small")))
        with patch("oof_distill.sha256", return_value="hash"), patch("oof_distill.torch.load", side_effect=chunks):
            prob, _ = teacher_targets(records, y, "test", 2.)
        expected = (alternatives(logits, y) / 2).softmax(-1).mean(0)
        torch.testing.assert_close(prob, expected)
        chunks[0]["indices"] = chunks[0]["indices"].flip(0)
        with patch("oof_distill.torch.load", side_effect=chunks), self.assertRaises(ValueError):
            teacher_targets(records, y, "test", 2.)
