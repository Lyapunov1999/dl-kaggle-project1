"""Validation-only choice of inference views for one fixed 96-small checkpoint."""

import argparse
import csv
from pathlib import Path

import torch
from torch.nn import functional as F

from accuracy_data import load_data
from audit_generalization import load_series, read_predictions
from compare_accuracy import paired_deltas, write_report
from experiment import make_run_dir
from external_shift import independent_images
from frozen_hard import DEFAULT_AUDIT, metric, read_frozen, report_split
from mine_recent import OOF, RECENT
from predict import TestImages, cifar_pixels, read_template, validate_image_ids
from score_airbench import export_submission, predict_logits
from score_distribution import replay
from train_accuracy import read_json, sha256


# Each added view is evaluated both as generated and reflected horizontally.
FAMILIES = {"shift": 8, "scale": 2, "tone": 2, "rotate": 2}
RECIPES = {"base": (), "shift": ("shift",), "scale": ("scale",), "tone": ("tone",),
           "rotate": ("rotate",), "geometry": ("shift", "scale", "rotate"), "all": tuple(FAMILIES)}


def variants(x, family):
    """Transform normalized NCHW input, without any label or per-ID decisions."""
    if family == "shift":
        pad = F.pad(x, (1,) * 4, mode="reflect")
        for i in range(3):
            for j in range(3):
                if (i, j) != (1, 1):
                    yield pad[:, :, i:i+32, j:j+32]
    elif family == "scale":
        yield F.interpolate(x[:, :, 1:-1, 1:-1], 32, mode="bilinear", align_corners=False)
        yield F.pad(F.interpolate(x, 30, mode="bilinear", align_corners=False), (1,) * 4, mode="reflect")
    elif family == "tone":
        gray = x.mean(1, keepdim=True)
        yield gray + .7 * (x - gray) + .12
        yield gray + 1.15 * (x - gray) - .12
    elif family == "rotate":
        for sign in (-1, 1):
            theta = x.new_tensor([[.996195, -.087156 * sign, 0], [.087156 * sign, .996195, 0]])
            grid = F.affine_grid(theta.expand(len(x), -1, -1), x.shape, align_corners=False)
            yield F.grid_sample(x, grid, padding_mode="reflection", align_corners=False)
    else:
        raise ValueError(f"Invalid view family: {family}")


def view_logits(model, x, cfg, families):
    from train_airbench import normalized

    views = {"base": predict_logits(model, x, cfg)}
    for family in families:
        batches = []
        for part in x.split(512):
            pixels = normalized(part, cfg["mean"], cfg["std"]).float()
            logits = []
            for view in variants(pixels, family):
                for side in (view, view.flip(-1)):
                    logits.append(model(side.half().contiguous(memory_format=torch.channels_last)).float())
            batches.append(torch.stack(logits, dim=1))
        views[family] = torch.cat(batches).cpu()
        if not torch.isfinite(views[family]).all():
            raise ValueError("Non-finite logits")
    return views


def combine(views, recipe):
    extras = RECIPES[recipe]
    if not extras:
        return views["base"]
    average = torch.stack([views[name].mean(1) for name in extras]).mean(0)
    return .5 * (views["base"] + average)


def select(views, y, difficult):
    # No decrease in overall development accuracy allowed; break ties by cost.
    scores = {}
    for name, families in RECIPES.items():
        hits = combine(views, name).argmax(1) == y
        scores[name] = dict(correct=int(hits.sum()), difficult_correct=int(hits[difficult].sum()),
                            passes=6 + 2 * sum(FAMILIES[k] for k in families))
    eligible = [k for k, s in scores.items() if s["correct"] >= scores["base"]["correct"]]
    choice = max(eligible, key=lambda k: (scores[k]["difficult_correct"], scores[k]["correct"], -scores[k]["passes"]))
    return choice, scores


def diagnostics(views, chosen, y, hard):
    first, second = views["base"].argsort(dim=1, descending=True, stable=True)[:, :2].T
    after = chosen.argmax(1)
    groups = {"overall": torch.ones_like(hard), "hard": hard, "rest": ~hard}
    answers = torch.cat([views["base"][:, None], *(views[k] for k in FAMILIES)], 1).argmax(2)
    return dict(paired=paired_deltas({"tta": first}, {"tta": after}, y, groups)["tta"],
                hard_top2_only=int((hard & (second == y)).sum()),
                hard_top2_promotions=int((hard & (second == y) & (after == y)).sum()),
                any_view_hard=metric((answers == y[:, None]).any(1)[hard]))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark_limit = 3
    trial = args.trial
    out = make_run_dir(trial / "views")
    print("Output:", out, flush=True)
    digest = sha256(trial / "split.json")
    split = read_json(trial / "split.json")
    train, val, (hx, hy), source = load_data(cache_path="outputs/accuracy_pixels.pt")
    (tx, ty), (vx, vy) = replay(train, val, split, source)
    record = read_json(trial / "training_scores.json")
    if (sha256(trial / "96-small/final.pt") != record["checkpoint_sha256"] or digest != sha256(OOF / "split.json")):
        raise ValueError("Checkpoint or split changed")
    reference = []
    for root in RECENT.values():
        m, conf = load_series(root, "96-small", digest)
        reference.append(predict_logits(m, vx, conf).argmax(1))
        del m
    difficult = (torch.stack(reference) != vy).sum(0) >= 2
    model, cfg = load_series(trial, "96-small", digest)
    dev = view_logits(model, vx, cfg, FAMILIES)
    choice, scores = select(dev, vy, difficult)
    if scores["base"]["correct"] != record["validation"]["correct"]:
        raise ValueError("Development baseline did not reproduce")
    lock = dict(checkpoint_sha256=record["checkpoint_sha256"], split_sha256=digest, recipe=choice,
                difficult_count=int(difficult.sum()), development_count=len(vy), scores=scores)
    write_report(out / "selection.json", lock)
    print(lock, flush=True)
    with (OOF / "training_difficulty.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    if ([int(r["id"]) for r in rows] != split["train_ids"] or
            sha256(OOF / "training_difficulty.csv") != read_json(OOF / "96-small/config.json")["training_difficulty_sha256"]):
        raise ValueError("Training cohort mismatch")
    train_hard = torch.tensor([int(r["wrong_count"]) >= 2 for r in rows])
    stages = [combine(view_logits(model, b, cfg, RECIPES[choice]), choice) for b in tx.split(4000)]
    hits = torch.cat(stages).argmax(1) == ty
    report = dict(selection_sha256=sha256(out / "selection.json"), train=metric(hits),
                  training_hard=metric(hits[train_hard]), kaggle_private_accuracy=None)
    print("Fit:", report, flush=True)
    template = Path("sample_submission.csv")
    columns, order = read_template(template)
    images = TestImages("test_images", transform=cifar_pixels)
    validate_image_ids(images, order)
    idx = {i: j for j, i in enumerate(images.ids)}
    cx = torch.stack([images[idx[i]] for i, _ in order])
    ox, oy, _, audit, _ = independent_images(None, torch.cat((train[0], val[0], hx)), cx, "cuda")
    ref = read_json(DEFAULT_AUDIT / "summary.json")["official_source"]
    if any(ref[k] != audit[k] for k in ("retained_indices_sha256", "retained_pixels_sha256", "competition_pixels_sha256")):
        raise ValueError("Independent dataset changed")
    baseline = read_json(trial / "independent/summary.json")
    for name, xx, yy, ids in (("heldout", hx, hy, source["test_ids"]), ("official", ox, oy, range(len(oy)))):
        logits = view_logits(model, xx, cfg, FAMILIES)
        selected = combine(logits, choice)
        _, _, hard = read_frozen(DEFAULT_AUDIT / f"{name}.csv", ids, yy)
        correct = logits["base"].argmax(1) == yy
        for label, group in (("overall", correct), ("hard", correct[hard])):
            if int(group.sum()) != baseline[name]["models"]["trial"][label]["correct"]:
                raise ValueError(f"Could not reproduce {name}/{label} baseline")
        report[name] = report_split(DEFAULT_AUDIT, out, name, ids, yy, selected)
        report[name]["view_diagnostics"] = diagnostics(logits, selected, yy, hard)
        print(name, report[name]["view_diagnostics"], flush=True)
    comp = view_logits(model, cx, cfg, RECIPES[choice])
    if not torch.equal(comp["base"].argmax(1), read_predictions(trial / "independent/submission.csv", order)):
        raise ValueError("Original submission did not reproduce")
    pred = combine(comp, choice).argmax(1)
    report["changed"] = int((pred != comp["base"].argmax(1)).sum())
    path = out / "submission.csv"
    report["submission"] = export_submission(path, columns, order, [i for i, _ in order], pred)
    if not torch.equal(read_predictions(path, order), pred):
        raise ValueError("Incorrect CSV mapping")
    write_report(out / "submission.csv.metadata.json", dict(lock, template_sha256=sha256(template),
                                                            submission=report["submission"]))
    write_report(out / "summary.json", report)
    print("Changes vs baseline:", report["changed"], flush=True)


if __name__ == "__main__":
    main()
