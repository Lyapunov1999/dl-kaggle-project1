"""CPU-only tests of fixed prediction metrics and paired comparisons."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from paired_eval import check_pairing, predict, validate_completion
from paired_report import SPLITS, VIEW_NAMES, compare, gallery, joint_metrics, linear_cka, pair_metrics, scores


class PairedEvaluationTest(unittest.TestCase):
    def test_early_stop_requires_real_checkpoint_and_patience(self):
        rule = dict(interval=5, patience=5, min_delta_pp=.1, monitor="val_acc")
        cfg = dict(epochs=100, early_stopping=rule, steps_per_epoch=3)
        # The first grid point no longer has a checkpoint, so it can count
        # for patience but cannot beat epoch 10 in selection.
        rows = [dict(epoch=n, val_acc=.8 - n/1000, eligible=n >= 10 and n % 5 == 0)
                for n in range(1, 31)]

        def state(n, selected=10):
            return dict(epoch=n, best_epoch=selected, config=cfg, split_sha256="same", history=rows[:n],
                        scheduler=dict(step=n*3))

        lock = dict(completed_epochs=30, stop_reason="early_stopping", epoch=10, validation=rows[9],
                    split_sha256="same")
        self.assertEqual(validate_completion(cfg, lock, state(30), state(10)), (30, "early_stopping"))
        with self.assertRaisesRegex(ValueError, "stale"):
            validate_completion(cfg, dict(lock, completed_epochs=25), state(25), state(10))
        with self.assertRaisesRegex(ValueError, "best available"):
            validate_completion(cfg, dict(lock, epoch=5, validation=rows[4]), state(30, 5), state(5, 5))
        with self.assertRaisesRegex(ValueError, "step"):
            validate_completion(cfg, lock, dict(state(30), scheduler=dict(step=88)), state(10))
        with self.assertRaisesRegex(ValueError, "stopping point"):
            validate_completion(cfg, dict(lock, stop_reason="max_epochs"), state(30), state(10))
        with self.assertRaisesRegex(ValueError, "stopping point"):
            validate_completion(cfg, dict(lock, completed_epochs=29), state(29), state(10))
        # Fixed-budget completion under the same early-stopping protocol.
        rows[:] = [dict(epoch=n, val_acc=.6+n/500 if n % 5 == 0 else None, eligible=n % 5 == 0)
                   for n in range(1, 101)]
        lock.update(completed_epochs=100, stop_reason="max_epochs", epoch=100,
                    validation=rows[-1], stale_checks=0)
        final = dict(state(100, 100), scheduler=dict(last_epoch=300))
        self.assertEqual(validate_completion(cfg, lock, final, final), (100, "max_epochs"))

    def test_pairs_reject_different_seed_or_budget(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for arm in "AB":
                (root / arm).mkdir()
                cfg = dict(seed=2026, epochs=65, arm=arm, autoaugment=arm == "B")
                (root / arm / "config.json").write_text(json.dumps(cfg))
            check_pairing(root, "AB")
            for field in ("seed", "epochs"):
                trial = dict(cfg, **{field: cfg[field]+1})
                (root / "B" / "config.json").write_text(json.dumps(trial))
                with self.assertRaisesRegex(ValueError, field):
                    check_pairing(root, "AB")

    def test_topk_recall_and_confusion_ties(self):
        z = torch.zeros(6, 10)
        y = torch.tensor([0, 1, 2, 4, 9, 1])
        z[-1, 9] = 2
        row = scores(z, y)
        self.assertEqual([row[f"top{k}"] for k in (1, 2, 3, 5)], [1, 2, 4, 5])
        self.assertEqual(row["confusion"][1][9], 1)
        self.assertEqual(row["confusions_both_ways"]["汽车↔卡车"], 1)
        self.assertEqual(row["recall"]["airplane"], 1)
        self.assertEqual(row["recall"]["automobile"], 0)
        self.assertIsNone(row["recall"]["ship"])

    def test_corrected_harmed_intersection_oracle_and_phi(self):
        y = torch.tensor([1, 9, 3, 5])
        a, b = torch.tensor([9, 9, 5, 5]), torch.tensor([2, 9, 3, 3])
        row = pair_metrics(a, b, y)
        self.assertEqual([row[k] for k in ("fixes", "breaks", "net", "both_wrong")], [1, 1, 0, 1])
        self.assertEqual(row["oracle_accuracy"], .75)
        self.assertEqual(row["error_phi"], 0)
        self.assertIsNone(pair_metrics(y, b, y)["error_phi"])
        self.assertEqual(pair_metrics(a, a, y)["error_phi"], 1)
        self.assertEqual(row["confusions"]["汽车↔卡车"]["removed"], 1)
        self.assertEqual(row["confusions"]["汽车↔卡车"]["fixed"], 0)

    def test_joint_interaction_excludes_references(self):
        y = torch.zeros(4, dtype=torch.long)
        wrong = y + 1
        row = joint_metrics({"A0": y, "A": wrong, "B": wrong, "C0": wrong, "C": wrong, "D": y}, y)
        self.assertEqual(row["interaction"]["delta_pp"], 100)
        self.assertEqual(row["unique_correct"]["D"], 0)
        self.assertEqual(row["all_wrong"], 0)
        self.assertNotIn("interaction", joint_metrics({"A0": y, "B": y, "C": y, "D": y}, y))

    def test_feature_comparison_and_gallery(self):
        model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3072, 10)).eval()
        x, y = torch.zeros(3, 3, 32, 32, dtype=torch.uint8), torch.arange(3)
        x[:, 0, 1, 2] = torch.arange(3)
        features = []
        cfg = dict(mean=[0.]*3, std=[1.]*3)
        self.assertEqual(predict(model, x, cfg, 0, features=features).shape, (3, 10))
        self.assertEqual(features[0].shape, (3, 3072))
        self.assertFalse(model[-1]._forward_pre_hooks)
        u = torch.eye(7)
        self.assertAlmostEqual(linear_cka(u, torch.cat([u, u], 1) * 2 + 5), 1.)
        self.assertIsNone(linear_cka(u, u*0))
        self.assertIsNone(linear_cka(u, u, torch.arange(7)))
        masks = dict(H386=y < 2, common97=y == 1, persistent95=y == 1)
        cache = {"A": {"predictions": {"official": {"six_view": y}}}}
        html = gallery(cache, x, y, masks)
        self.assertEqual(html.count('src="data:image/png;base64,'), 2)
        self.assertIn('data-group="common persistent rescue"', html)

    def test_end_to_end_comparison(self):
        x, y = torch.zeros(10, 3, 32, 32, dtype=torch.uint8), torch.arange(10)
        data = {name: (x, y) for name in ("validation", "heldout", "official", "cifar102")}
        masks = dict(H386=y < 5, ordinary=y >= 5, common97=y < 4, persistent95=y < 3)
        models, cache = {}, {}
        for arm in "ABCD":
            p = y if arm in "BD" else (y+1) % 10
            z = torch.eye(10)[p]
            cache[arm] = dict(predictions={key: {v: p for v in VIEW_NAMES} for key in data},
                              heldout_features=z)
            models[arm] = dict(selected_epoch=2, epochs=3, parameters=50, train_seconds=1.,
                               speed={v: dict(median_us_per_image=2.) for v in VIEW_NAMES},
                               scores={k: {v: scores(z, y) for v in VIEW_NAMES} for k in SPLITS})
        models["D"].update(selected_epoch=30, completed_epochs=55, epochs=100, stop_reason="early_stopping")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            compare(root, models, cache, data, masks, {"accuracy": (y+1) % 10})
            result = json.loads((root / "comparison.json").read_text(encoding="utf8"))
            self.assertEqual(result["pairs"]["B-A"]["cifar102"]["six_view"]["transfer_ratio"], 1.)
            self.assertEqual(result["historical"]["D"]["corrected_persistent95"], [0, 1, 2])
            text = (root / "comparison.md").read_text(encoding="utf8")
            self.assertIn("增强增益差", text)
            self.assertIn("2 / 3 / 3 | 达到上限", text)
            self.assertIn("30 / 55 / 100 | 验证早停", text)
            self.assertIn("updateMatrix()", (root / "hard_gallery.html").read_text(encoding="utf8"))


if __name__ == "__main__":
    unittest.main()
