import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from score_airbench import estimate_unlabeled, export_submission


class AirbenchScoringTest(unittest.TestCase):
    def test_atc_calibrates_on_validation_even_with_ties(self):
        logits = torch.tensor([[1., 0.], [1., 0.], [3., 0.], [5., 0.]])
        for n in range(5):
            correct = torch.arange(4) < n
            for result in estimate_unlabeled(logits, correct, logits).values():
                self.assertEqual(result["estimated_accuracy"], n / 4)

    def test_atc_applies_threshold_to_new_images(self):
        dev = torch.tensor([[1., 0.], [2., 0.], [3., 0.]])
        target = torch.tensor([[0., 0.], [0., 4.]])
        for result in estimate_unlabeled(dev, torch.tensor([False, True, True]), target).values():
            self.assertEqual(result["estimated_accuracy"], 0.5)

    def test_export_preserves_template_ids_and_order(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "submission.csv"
            export_submission(path, ["id", "label"], [(4, "004"), (1, "001")],
                              [1, 4], torch.tensor([8, 2]))
            with path.open(newline="") as file:
                self.assertEqual(list(csv.reader(file)), [["id", "label"], ["004", "2"], ["001", "8"]])
