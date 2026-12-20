"""Run the precommitted comparisons sequentially on one GPU; resumable between epochs."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone


def plan():
    for arm in ("C", "D", "A", "B", "E", "C0"):
        yield arm, 100


def readme_table(result, root):
    rows = ["|组别 · 提交|最佳轮 / 已训轮|参数|验证|留出|官方 / 9846|10.2 / 9850|H / 386|共同错 / 97|持续错 / 95|",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm, info in result["models"].items():
        s = info["scores"]
        name = f"[{arm}](./{root.as_posix()}/{arm}/evaluation/submission.csv)"
        parts = [name, f"{info['selected_epoch']} / {info['completed_epochs']}", f"{info['parameters']:,}"]
        parts += [f"{s[k]['six_view']['accuracy']:.2%}" for k in ("validation","heldout","official","cifar102")]
        parts += [str(s[k]["six_view"]["top1"]) for k in ("H386", "common97", "persistent95")]
        rows.append("|" + "|".join(parts) + "|")
    rows.append("")
    for key in ("B-A", "D-C", "C-A", "D-B", "E-D"):
        if key not in result["pairs"]:
            continue
        row = result["pairs"][key]
        s = row["cifar102"]["six_view"]
        rows.append(f"- **{key}**：官方 {row['official']['six_view']['delta_pp']:+.3f} pp；"
                    f"10.2 改对 {s['fixes']}、误伤 {s['breaks']}、净 {s['net']:+d}（{s['delta_pp']:+.3f} pp，"
                    f"双侧 McNemar p={s['exact_p']:.3g}），两者共同错 {s['both_wrong']}，"
                    f"理论上限 {s['oracle_accuracy']:.2%}。")
    interaction = result["joint"]["cifar102"]["six_view"].get("interaction")
    if interaction:
        a, b = interaction["image_normal_95_pp"]
        rows.append(f"- 10.2 上 (D−C)−(B−A) = {interaction['delta_pp']:+.3f} pp，"
                    f"逐图差分近似 95% 区间 [{a:+.3f}, {b:+.3f}] pp；非纯架构因果效应。")
    return "\n".join(rows)


def refresh(root):
    # Only the explicit results block for this particular study may change.
    path = Path("README.md")
    raw = path.read_bytes()
    start, end = (f"<!-- {root.as_posix()}:{tag} -->".encode() for tag in ("begin", "end"))
    if raw.count(start) != 1 or raw.count(end) != 1:
        raise ValueError("README study markers missing or not unique")
    before, rest = raw.split(start)
    _, after = rest.split(end)
    result = json.loads((root / "comparison.json").read_text(encoding="utf8"))
    table = readme_table(result, root).encode("utf8")
    temp = root / "readme.tmp"
    temp.write_bytes(before + start + b"\n\n" + table + b"\n\n" + end + after)
    if path.read_bytes() != raw:
        raise RuntimeError("Concurrent README change")
    temp.replace(path)


def run(root, update_readme, source=None):
    from paired_curves import render
    if root.resolve() == Path("runs/paired_v1").resolve() or (source and source.resolve() == root.resolve()):
        raise ValueError("Use a separate destination for the capped study")
    def execute(script, arm, *extra):
        cmd = [sys.executable, "-u", script, "--root", str(root), "--arm", arm, *extra]
        with (root / "queue.log").open("a", encoding="utf8") as log:
            print(datetime.now(timezone.utc).isoformat(), cmd, file=log, flush=True)
            subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)

    for arm, stop in plan():
        folder = root / arm
        finished = folder / "selection.json"
        if not finished.exists():
            extra = ["--source", str(source)] if source and arm not in ("A", "B") else []
            execute("paired_train.py", arm, "--until", str(stop), "--resume", *extra)
        if not finished.exists():
            raise RuntimeError(f"Incomplete {arm} at end of budget")
        render(root)
        if arm in ("C", "A"):
            continue
        partners = {"B": "A", "D": "C"}
        extra = ["--also", partners[arm]] if arm in partners else []
        execute("paired_eval.py", arm, *extra)
        if update_readme:
            refresh(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--update-readme", action="store_true")
    parser.add_argument("--source", type=Path, help="Paused Shake study; never used to initialize A or B")
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=args.resume)
    with (args.root / "queue.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.root, args.update_readme, args.source)
