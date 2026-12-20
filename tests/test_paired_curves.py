import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from paired_curves import ARMS, render


class CurvesTest(unittest.TestCase):
    def test_pending_and_header_only_groups(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "C0").mkdir()
            (root / "C0" / "metrics.csv").write_text("epoch,train_loss,val_loss\n")
            html = render(root).read_text(encoding="utf-8")
            self.assertEqual(html.count("尚无实测记录"), 4)
            self.assertEqual(html.count("尚无记录"), len(ARMS))
            self.assertNotIn("https://", html)

    def test_sparse_validation_and_old_schema(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for arm in ["A", "B"]:
                (root / arm).mkdir()
            (root / "A" / "metrics.csv").write_text("epoch,val_acc,lr_end\n2,0.9012,0.0\n")
            with (root / "B" / "metrics.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["epoch", "train_loss", "val_loss", "val_acc", "lr_end", "extra"])
                for ep in range(1, 23):
                    writer.writerow([ep, 1., .55 if ep % 5 == 0 else None,
                                     .72 if ep % 5 == 0 else None, .001, "<bad>"])
            html = render(root).read_text(encoding="utf-8")
            self.assertEqual(html.count("<svg "), 4)
            self.assertIn("验证 90.12% · 第 2 轮", html)
            self.assertIn("验证 72.00% · 第 20 轮", html)
            self.assertIn("<td>0</td>", html)
            self.assertNotIn("<bad>", html)
            val_loss = html.split("<h2>验证损失</h2>")[1].split("</section>")[0]
            self.assertEqual(val_loss.count("<circle "), 4)
            self.assertNotIn('data-arm="A"', val_loss)
            b = html.split("<summary>B · ")[1].split("</details>")[0]
            self.assertEqual(b.count("<tr><td>"), 20)
            self.assertIn("<tbody><tr><td>22</td>", b)
            self.assertNotIn("<tr><td>2</td>", b)


if __name__ == "__main__":
    unittest.main()
