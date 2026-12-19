import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch

from accuracy_data import load_data, load_pixels, stratified_indices
from PIL import Image


class AccuracyDataTest(unittest.TestCase):
    def test_split_keeps_classes_balanced_and_stable_when_csv_rows_move(self):
        ids = list(range(1000, 1200))
        labels = torch.arange(10).repeat_interleave(20)
        forward = stratified_indices(ids, labels, seed=42)
        reverse = stratified_indices(ids[::-1], labels.flip(0), seed=42)
        members = {}
        for name, count in [("train", 18), ("val", 1), ("test", 1)]:
            self.assertEqual(labels[forward[name]].bincount().tolist(), [count] * 10)
            original_ids = [ids[i] for i in forward[name].tolist()]
            reordered_ids = [ids[-1-i] for i in reverse[name].tolist()]
            self.assertEqual(original_ids, reordered_ids)
            members[name] = set(original_ids)
        self.assertEqual(members["train"] | members["val"] | members["test"], set(ids))
        self.assertFalse(members["train"] & members["val"] or members["train"] & members["test"]
                         or members["val"] & members["test"])

    def test_manifest_roundtrips_through_json_and_rejects_duplicate_pixels(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            images, labels = root / "images", root / "labels.csv"
            images.mkdir()
            rows = ["id,filename,label"]
            for image_id in range(30):
                filename = f"train_{image_id:05}.png"
                Image.new("RGB", (32, 32), (image_id, 0, 0)).save(images / filename)
                rows.append(f"{image_id},{filename},{image_id // 3}")
            labels.write_text("\n".join(rows), encoding="utf-8")
            _, _, _, manifest = load_data(images, labels)
            self.assertEqual(json.loads(json.dumps(manifest)), manifest)
            Image.new("RGB", (32, 32), (0, 0, 0)).save(images / "train_00001.png")
            with self.assertRaisesRegex(ValueError, "Exact duplicate RGB images at IDs 0 and 1"):
                load_data(images, labels)

    def test_cache_path_cannot_replace_a_checkpoint(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            checkpoint = root / "weights.pt"
            torch.save({"model": {"weight": torch.zeros(1)}}, checkpoint)
            original = checkpoint.read_bytes()
            dataset = SimpleNamespace(samples_sha256="mock", samples=[])
            with self.assertRaisesRegex(ValueError, "Refusing to replace a non-cache file"):
                load_pixels(dataset, root / "images", root / "labels.csv", checkpoint, workers=1)
            self.assertEqual(checkpoint.read_bytes(), original)
