import unittest

import torch
from torch import nn

from merge_airbench import average_delta, recalibrate


class WeightMergeTest(unittest.TestCase):
    def test_parameter_geometry(self):
        parent = {"value": torch.tensor([1., 1.]).half()}
        a = {"value": torch.tensor([2., 1.]).half()}
        b = {"value": torch.tensor([1., 3.]).half()}
        torch.testing.assert_close(average_delta(parent, [a, b])["value"], torch.tensor([1.5, 2.]))
        torch.testing.assert_close(average_delta(parent, [b, a], 2.)["value"], torch.tensor([2., 3.]))
        self.assertEqual(parent["value"].tolist(), [1., 1.])
        with self.assertRaises(ValueError):
            average_delta(parent, [a, {"value": torch.tensor([1.])}])

    def test_bn_statistics_only_use_selected_batches(self):
        model = nn.Sequential(nn.BatchNorm2d(2), nn.Dropout(.9))
        values = torch.arange(8.).reshape(4, 2, 1, 1)
        model[0].running_mean.fill_(20.)
        model[0].num_batches_tracked.fill_(7)
        recalibrate(model, values, torch.tensor([0, 1, 2, 3]), 2)
        torch.testing.assert_close(model[0].running_mean, torch.tensor([3., 4.]))
        self.assertEqual(model[0].num_batches_tracked.item(), 2)
        self.assertEqual(model[0].momentum, .1)
        self.assertFalse(model.training)
        self.assertFalse(model[0].training)
        with self.assertRaises(ValueError):
            recalibrate(model, values, torch.arange(3), 2)
