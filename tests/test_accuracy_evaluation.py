import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from experiment import write_json
from train_accuracy import evaluate_test, sha256


class FinalHoldoutTest(unittest.TestCase):
    def test_exactly_95_percent_does_not_open_the_holdout(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            checkpoint = run / "best.pt"
            checkpoint.write_bytes(b"selected weights")
            write_json(run / "config.json", {})
            write_json(run / "selection.json", {
                "checkpoint_sha256": sha256(checkpoint),
                "train": {"accuracy": 0.99},
                "validation": {"accuracy": 0.95},
            })
            with patch("train_accuracy.load_data") as load_data:
                with self.assertRaisesRegex(ValueError, "final holdout was not scored"):
                    evaluate_test(run, torch.device("cpu"))
                load_data.assert_not_called()
            self.assertFalse((run / "holdout_result.json").exists())
