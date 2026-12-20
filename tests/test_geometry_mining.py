import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch

from geo_probe import summarize, transform, VIEWS as PROBE
from geometry_mining import margin, select, warp, VIEWS
from experiment import write_json


class GeometryTest(unittest.TestCase):
    def test_original_geometry_metadata_roundtrip_still_rejects_changed_views(self):
        from audit_generalization import load_series
        import sys
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            sys.modules, train_airbench=SimpleNamespace(build_net=lambda _: torch.nn.Identity())
        ):
            root = Path(tmp)
            folder = root / "96-small"
            folder.mkdir()
            cfg = dict(variant="96-small", tta=2, split_sha256="abc", refinement=dict(geometry=dict(views=VIEWS)))
            torch.save(dict(config=cfg, model={}), folder / "final.pt")
            write_json(folder / "config.json", cfg)
            _, loaded = load_series(root, "96-small", "abc")
            self.assertEqual(loaded["refinement"]["geometry"]["views"], [list(v) for v in VIEWS])
            cfg["refinement"]["geometry"]["views"] = VIEWS[1:]
            write_json(folder / "config.json", cfg)
            with self.assertRaises(ValueError):
                load_series(root, "96-small", "abc")

    def test_pair_selection_prefers_flips_and_preserves_class_counts(self):
        y = torch.arange(2).repeat_interleave(5)
        clean = torch.tensor([True, True, True, True, False] * 2)
        misses = torch.tensor([1, 2, 0, 0, 4, 0, 0, 0, 1, 3])
        gap = torch.tensor([-.1, -2., .1, .5, -4., .8, .4, .5, -.1, -7.])
        idx = select(clean, misses, gap, y, cap=2)
        self.assertEqual(idx.tolist(), [1, 0, 8, 6])
        self.assertTrue(clean[idx].all())
        self.assertEqual(y[idx].bincount().tolist(), [2, 2])

    def test_margin_excludes_truth(self):
        scores = torch.tensor([[1., 3., 2.], [2., 3., 5.]])
        self.assertEqual(margin(scores, torch.tensor([1, 0])).tolist(), [1., -3.])
        self.assertEqual(scores[0, 1].item(), 3.)

    def test_images_remain_finite_and_translation_is_three_pixels(self):
        x = torch.arange(32.).reshape(1, 1, 1, 32).expand(1, 3, 32, 32)
        torch.testing.assert_close(warp(x, VIEWS[1])[..., :-3], x[..., 3:])
        for view in [warp(x, p) for p in VIEWS] + [transform(x, *p) for p in PROBE]:
            self.assertEqual(view.shape, x.shape)
            self.assertTrue(view.isfinite().all())

    def test_probe_requires_every_view_to_be_correct(self):
        y = torch.tensor([0, 1, 2])
        predictions = y.repeat(5, 1)
        predictions[0, 0] = 1
        predictions[-1, 2] = 1
        summary = summarize(predictions, y)
        self.assertEqual(summary["clean"]["correct"], 2)
        self.assertEqual(summary["all_four"]["correct"], 2)
        self.assertEqual(summary["clean_and_all_four"]["correct"], 1)
        self.assertEqual(summary["correct_to_wrong_any"], 1)
