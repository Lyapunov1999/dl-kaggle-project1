"""Measure shortcut sensitivity on new geometric views, not used to fit or select weights."""

import argparse
import csv
import hashlib
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from audit_generalization import load_series
from compare_accuracy import write_report
from mine_recent import OOF, RECENT, read_source
from score_airbench import accuracy
from train_accuracy import read_json, sha256


# (content rotation in degrees, horizontal displacement in pixels, magnification)
VIEWS = ((-6, -2, .93), (-6, 2, 1.07), (6, -2, 1.07), (6, 2, .93))


def transform(x, angle, dx, zoom):
    # affine_grid maps output to input: undo the translation, then rotate/scale.
    r = math.radians(angle)
    c, s = math.cos(r) / zoom, math.sin(r) / zoom
    shift = 2 * dx / x.size(3)
    theta = x.new_tensor([[c, -s, -c * shift], [s, c, -s * shift]], dtype=torch.float32)
    grid = F.affine_grid(theta.expand(len(x), -1, -1), x.shape, align_corners=False)
    return F.grid_sample(x.float(), grid, mode="bilinear", padding_mode="reflection",
                         align_corners=False).to(x.dtype)


def mined_masks(path, ids):
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    index = {int(r["id"]): r for r in rows}
    if len(rows) != len(index) or set(index) != set(ids):
        raise ValueError("Geometry mining IDs do not match the training split")
    flags = {"1": True, "0": False}
    clean = torch.tensor([flags[index[i]["clean_correct"]] for i in ids])
    misses = torch.tensor([int(index[i]["misses"]) for i in ids])
    chosen = torch.tensor([flags[index[i]["selected"]] for i in ids])
    if (chosen & ~clean).any() or (misses < 0).any():
        raise ValueError("Invalid geometry mining flags")
    return clean & (misses > 0), chosen


def summarize(pred, y):
    """pred is [5, N]: clean followed by the four prespecified views."""
    clean, views = pred[0], pred[1:]
    correct, hits = clean == y, views == y
    all_four = hits.all(0)
    return {
        "clean": accuracy(correct),
        "all_four": accuracy(all_four),
        "clean_and_all_four": accuracy(correct & all_four),
        "mean_view_accuracy": float(hits.double().mean()),
        "any_prediction_changed": int((views != clean).any(0).sum()),
        "correct_to_wrong_any": int((correct & ~all_four).sum()),
        "wrong_to_correct_any": int((~correct & hits.any(0)).sum()),
        "views": [
            dict(**accuracy(ok), changed=int((view != clean).sum()),
                 correct_to_wrong=int((correct & ~ok).sum()), wrong_to_correct=int((~correct & ok).sum()))
            for view, ok in zip(views, hits, strict=True)
        ],
    }


@torch.inference_mode()
def predict(root, digest, x):
    from train_airbench import normalized

    if sha256(root / "split.json") != digest:
        raise ValueError(f"Grouped split mismatch: {root}")
    net, cfg = load_series(root, "96-small", digest)
    batches = []
    for batch in x.split(512):
        pixels = normalized(batch, cfg["mean"], cfg["std"])
        predictions = []
        for view in (None, *VIEWS):
            inputs = pixels if view is None else transform(pixels, *view)
            logits = net(inputs.contiguous(memory_format=torch.channels_last))
            if not torch.isfinite(logits).all():
                raise ValueError(f"Non-finite logits: {root}")
            predictions.append(logits.argmax(1))
        batches.append(torch.stack(predictions).cpu())
    return torch.cat(batches, dim=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True, help="Locked B run")
    parser.add_argument("--trial", type=Path, required=True, help="Locked geometry run")
    args = parser.parse_args()
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark_limit = 3
    (tx, ty), (vx, vy), split, records = read_source()
    path = args.trial / "geometry.csv"
    digest = sha256(OOF / "split.json")
    train_ids = split["train_ids"]
    hard = torch.tensor([int(r["wrong_count"]) >= 2 for r in records])
    mining = read_json(args.trial / "96-small/config.json")["refinement"]["geometry"]
    if sha256(path) != mining["sha256"]:
        raise ValueError("Geometry mining CSV has changed")
    mined, chosen = mined_masks(path, train_ids)
    if int(hard.sum()) != 3137 or len(vy) != 2500 or not mined.any():
        raise ValueError("Unexpected cohort sizes")
    if (int(mined.sum()) != mining["flips"] or int((chosen & mined).sum()) != mining["selected_flips"]
            or ty[chosen].bincount().tolist() != [mining["extra_per_class"]] * 10):
        raise ValueError("Geometry cohort counts differ from training")
    selected = hard | mined | chosen
    x = torch.cat([tx[selected], vx])
    y = torch.cat([ty[selected], vy])
    ids = torch.cat([torch.tensor(train_ids)[selected], torch.tensor(split["val_ids"])])
    dev = torch.arange(len(y)) >= int(selected.sum())
    groups = {
        "cluster_validation": dev,
        "training_hard": torch.cat([hard[selected], torch.zeros_like(vy, dtype=torch.bool)]),
        "mined_fragile": torch.cat([mined[selected], torch.zeros_like(vy, dtype=torch.bool)]),
        "selected": torch.cat([chosen[selected], torch.zeros_like(vy, dtype=torch.bool)]),
    }
    report = {
        "scope": "post-lock, single-view predictions only; no mirror, TTA or test data",
        "split_sha256": digest, "geometry_sha256": sha256(path),
        "views": [dict(rotation_degrees=a, horizontal_pixels=d, zoom=z) for a, d, z in VIEWS],
        "cohorts": {name: dict(n=int(mask.sum()), ids_sha256=hashlib.sha256(
            ",".join(map(str, sorted(ids[mask].tolist()))).encode("ascii")).hexdigest())
                    for name, mask in groups.items()},
        "hard_fragile_overlap": int((hard & mined).sum()), "models": {}, "paired": {},
        "selected_fragile_overlap": int((chosen & mined).sum()),
        "selected_hard_overlap": int((chosen & hard).sum()),
    }
    parent = RECENT["control"]
    parent_hash = sha256(parent / "96-small/final.pt")
    robust = {}
    for name, root in (("control", parent), ("B", args.reference), ("trial", args.trial)):
        fingerprint = sha256(root / "96-small/final.pt")
        if name != "control":
            config = read_json(root / "96-small/config.json")["refinement"]
            if (read_json(root / "training_scores.json")["checkpoint_sha256"] != fingerprint
                    or config["parent_sha256"] != parent_hash):
                raise ValueError(f"Checkpoint or control hash mismatch: {root}")
        pred = predict(root, digest, x)
        scores = {group: summarize(pred[:, mask], y[mask]) for group, mask in groups.items()}
        report["models"][name] = dict(checkpoint_sha256=fingerprint, **scores)
        robust[name] = (pred == y).all(0)
        print(name, {g: s["clean_and_all_four"] for g, s in scores.items()}, flush=True)
    for base in ("control", "B"):
        before, after = robust[base], robust["trial"]
        report["paired"][f"trial_vs_{base}"] = {
            g: dict(clean_and_all_four_fixes=int((mask & ~before & after).sum()),
                    clean_and_all_four_breaks=int((mask & before & ~after).sum()))
            for g, mask in groups.items()
        }
    write_report(args.trial / "geo_probe.json", report)


if __name__ == "__main__":
    main()
