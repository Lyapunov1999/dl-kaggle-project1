import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from paired_shake_train import ShakeTrainer, cosine, crop_flip, cutout_, shake_lr
from paired_train import fit, recipe, stopping, validate
from paired_study import plan
from shake26 import ShakeBlock


class PairedTrainingTest(unittest.TestCase):
    def test_queue_and_recovery_guards(self):
        jobs = list(plan())
        for arm in ("A", "B", "C", "D", "C0", "E"):
            stops = [stop for name, stop in jobs if name == arm]
            self.assertEqual(stops, sorted(set(stops)))
            self.assertEqual(stops, [100])
            self.assertEqual(recipe(arm)["epochs"], 100)
        with self.assertRaisesRegex(ValueError, "capped"):
            fit(Path("."), "C", 101, True)
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "B"
            folder.mkdir()
            (folder / "best.pt").write_bytes(b"preserve")
            with self.assertRaises(FileNotFoundError):
                fit(Path(tmp), "B", 3, True)
            self.assertEqual((folder / "best.pt").read_bytes(), b"preserve")

    def test_only_aa_changes(self):
        for control, trial in ("AB", "CD"):
            a, b = recipe(control), recipe(trial)
            self.assertEqual({k for k in a if a[k] != b[k]}, {"arm", "policy", "autoaugment"})
            self.assertFalse(a["autoaugment"])
        self.assertEqual(recipe("C0")["cutout"], 0)

    def test_stopping_uses_only_validation_grid_and_strict_improvement(self):
        rows = [dict(epoch=i, val_acc=.99 if i%5 else .8, train_loss=1/i) for i in range(1, 31)]
        rows[14]["val_acc"] = .801
        self.assertEqual(stopping(rows[:29]), (.8, 4))
        self.assertEqual(stopping(rows), (.8, 5))
        rows[24]["val_acc"] = .8012
        self.assertEqual(stopping(rows), (.8012, 1))

    def test_loss_and_accuracy_include_partial_batch(self):
        net = torch.nn.Identity()
        x = torch.tensor([[2., 0.]]*257)
        y = torch.tensor([0]*256+[1])
        acc, loss = validate(net, (x, y))
        self.assertEqual(acc, 256/257)
        self.assertAlmostEqual(loss, torch.nn.functional.cross_entropy(x, y).item(), places=6)

    def test_matched_prefix_and_smooth_decay(self):
        cfg = dict(recipe("D"), optimizer_steps=35100)
        self.assertAlmostEqual(shake_lr(cfg, 70*351), cosine(.01, 70, 1800))
        self.assertAlmostEqual(shake_lr(cfg, 85*351), shake_lr(cfg, 70*351)/2)
        self.assertEqual(shake_lr(cfg, 35100), 0.)
        with self.assertRaises(ValueError):
            shake_lr(cfg, 35101)

    def test_shake_cutout_clips_not_wraps(self):
        x = torch.ones(64, 3, 32, 32)
        y = crop_flip(x)
        self.assertTrue(y.is_contiguous(memory_format=torch.channels_last))
        self.assertTrue((y.sum((2, 3)) >= 28*28).all())
        cutout_(x, 16)
        zeros = (x == 0).sum((2, 3))
        self.assertTrue(((zeros >= 64) & (zeros <= 256)).all())
        self.assertTrue((zeros[:, :1] == zeros).all())

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "requires CUDA BF16")
    def test_graph_refreshes_shake_and_resume_preserves_rng_and_momentum(self):
        cfg = dict(recipe("C"), batch_size=8, steps_per_epoch=2, optimizer_steps=12)
        net = torch.nn.Sequential(ShakeBlock(3, 4, 1), torch.nn.AdaptiveAvgPool2d(1),
                                  torch.nn.Flatten(), torch.nn.Linear(4, 10)).to(
                                      device="cuda", memory_format=torch.channels_last)
        pair = torch.randn(16, 3, 32, 32, device="cuda").half(), torch.arange(16, device="cuda") % 10
        t = ShakeTrainer(net, cfg)
        t.epoch(pair, 1, None)
        self.assertEqual(net[0].branch1[1].num_batches_tracked.item(), 2)
        saved = copy.deepcopy(net.state_dict()), copy.deepcopy(t.optimizer.state_dict()), torch.cuda.get_rng_state()
        t.epoch(pair, 2, None)
        after = torch.cuda.get_rng_state()
        other = copy.deepcopy(net)
        other.load_state_dict(saved[0])
        resumed = ShakeTrainer(other, cfg)
        resumed.optimizer.load_state_dict(saved[1])
        torch.cuda.set_rng_state(saved[2])
        resumed.epoch(pair, 2, None)
        self.assertTrue(torch.equal(torch.cuda.get_rng_state(), after))
        for key, expected in net.state_dict().items():
            torch.testing.assert_close(other.state_dict()[key], expected, rtol=.001, atol=.0001)
        t.graph.replay()
        one = t.statistics.clone()
        t.graph.replay()
        self.assertFalse(torch.equal(one, t.statistics))


if __name__ == "__main__":
    unittest.main()
