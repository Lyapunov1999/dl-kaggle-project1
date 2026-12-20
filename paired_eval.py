"""Evaluate a *locked* development run. No training, model selection or downloads.

Example: python paired_eval.py --root runs/paired_v1 --arm B
Only the local CIFAR-10.2 train archive is accepted, and only here. Competition
images have no labels; their only uses are pixel exclusion and CSV prediction.
"""

import argparse
import csv
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import torch

from accuracy_data import load_data
from audit_generalization import read_predictions
from compare_accuracy import VIEWS, write_report
from data import CLASS_NAMES
from external_shift import independent_images
from fast_cifar import FastCifarResNet, evaluation_logits
from frozen_hard import DEFAULT_AUDIT, read_frozen
from paired_report import ARMS, compare, scores
from predict import TestImages, cifar_pixels, read_template, validate_image_ids
from score_airbench import TEMPLATE, export_submission
from train_accuracy import EVAL_BATCH_SIZE, inference_context, normalize, read_json, read_selection, sha256


REFERENCE = Path("runs/accuracy/20261219T024519Z_bec509ad")
PANEL = Path("runs/recent_hard/20261219T222200Z_1319a2ef/neighborhood/"
             "20261220T012554Z_fa3f80f3/cross_split_39.json")
TRAIN_ARCHIVE = Path.home() / "Downloads" / "cifar102_train.npz"
TRAIN_SHA256 = "03804f609934c2fdf3adfb708a820e8372284ee5ccac1e4d8aed9f2c87cab099"


def cohorts(y):
    """Rebuild H386 and 39-way joint misses from frozen, ID-aligned predictions."""
    history, _, hard = read_frozen(DEFAULT_AUDIT / "official.csv", range(len(y)), y)
    panel = read_json(PANEL)
    ids = hard.nonzero().flatten().tolist()
    if sorted(row["id"] for row in panel["rows"]) != ids:
        raise ValueError("39-way panel is not the original H386 cohort")
    common = torch.zeros_like(hard)
    for row in panel["rows"]:
        i, votes = row["id"], row["predictions"]
        if (row["truth"] != int(y[i]) or len(votes) != 39
                or any(votes[name] != int(pred[i]) for name, pred in history.items())):
            raise ValueError(f"Historical prediction mismatch at official ID {i}")
        common[i] = row["truth"] not in votes.values()
    if int(common.sum()) != 97 or not (common[716] and common[1148]):
        raise ValueError("Expected the frozen list of 97 joint misses")
    # Two subsequent successes documented in RESEARCH_RETROSPECTIVE.zh-CN.md §7.2.
    persistent = common.clone()
    persistent[[716, 1148]] = False
    return {"H386": hard, "ordinary": ~hard, "common97": common, "persistent95": persistent}, history


def datasets():
    train, val, held, manifest = load_data(cache_path="outputs/accuracy_pixels.pt")
    if manifest != read_json(REFERENCE / "split.json"):
        raise ValueError("Course images or 45k/2.5k/2.5k split changed")
    columns, rows = read_template(TEMPLATE)
    images = TestImages("test_images", transform=cifar_pixels)
    validate_image_ids(images, rows)
    positions = {key: i for i, key in enumerate(images.ids)}
    competition = torch.stack([images[positions[i]] for i, _ in rows])
    if len(rows) != 2000 or TRAIN_ARCHIVE.is_symlink() or sha256(TRAIN_ARCHIVE) != TRAIN_SHA256:
        raise ValueError("Expected original template and pinned CIFAR-10.2 train archive")
    labeled = torch.cat((train[0], val[0], held[0]))
    data = {"validation": val, "heldout": held}
    audits = {}
    for key, source, size in (("official", None, 9846), ("cifar102", TRAIN_ARCHIVE, 9850)):
        x, y, _, audit, _ = independent_images(source, labeled, competition, "cuda")
        if len(y) != size:
            raise ValueError(f"{key}: wrong denominator after deduplication: {len(y)}")
        data[key], audits[key] = (x, y), audit
    frozen = read_json(DEFAULT_AUDIT / "summary.json")["official_source"]
    if audits["cifar102"]["retained_indices_sha256"] != "829eddf53f07fb1218ca8d4f8c35639f6e6cfa45ffc3b2b531b0afaff17805a1":
        raise ValueError("CIFAR-10.2 retained rows changed")
    for key in ("sha256", "retained_indices_sha256", "retained_pixels_sha256", "competition_pixels_sha256"):
        if audits["official"][key] != frozen[key]:
            raise ValueError(f"Official split changed: {key}")
    audits["panel_sha256"] = sha256(PANEL)
    masks, history = cohorts(data["official"][1])
    return data, masks, history, audits, (competition, columns, rows)


def validate_completion(cfg, lock, last, best):
    """A pause or crash is not an early stop. Validate both ends of one trajectory."""
    limit, selected = cfg["epochs"], lock["epoch"]
    rule = cfg.get("early_stopping")
    # Legacy fixed-budget locks predate the two completion fields.
    done = lock.get("completed_epochs", None if rule else limit)
    reason = lock.get("stop_reason", None if rule else "max_epochs")
    if (type(done) is not int or type(selected) is not int or not 1 <= selected <= done <= limit
            or reason not in ("max_epochs", "early_stopping")
            or (reason == "max_epochs" and done != limit)
            or (reason == "early_stopping" and (not rule or done % rule["interval"]))):
        raise ValueError("Training did not reach a valid stopping point")
    for state, expected in ((last, done), (best, selected)):
        scheduler = state["scheduler"]
        steps = scheduler.get("step", scheduler.get("last_epoch"))
        if (state["config"] != cfg or state["split_sha256"] != lock["split_sha256"]
                or state["epoch"] != expected or state["best_epoch"] != selected
                or steps != expected * cfg["steps_per_epoch"]):
            raise ValueError("Locked trajectory, optimizer step or selected epoch mismatch")
    rows = last["history"]
    if ([row["epoch"] for row in rows] != list(range(1, done+1))
            or best["history"] != rows[:selected] or lock["validation"] != rows[selected-1]):
        raise ValueError("Locked validation does not match the best and last histories")
    if rule:
        from paired_train import RULE, stopping
        if rule != RULE:
            raise ValueError("Unknown validation stopping rule")
        # Historical check-ins without surviving weights still count towards
        # patience, but cannot be retroactively chosen for inference.
        eligible = [r for r in rows if r["eligible"] and r["epoch"] % rule["interval"] == 0]
        if not eligible or max(eligible, key=lambda r: r[rule["monitor"]])["epoch"] != selected:
            raise ValueError("Selected checkpoint is not the best available validation check-in")
        stale = stopping(rows)[1]
        if ((reason == "early_stopping") != (stale >= rule["patience"])
                or lock.get("stale_checks", stale) != stale or last.get("stale_checks", stale) != stale):
            raise ValueError("Stopping reason does not match stale validation checks")
    return done, reason


def locked(root, arm):
    folder = REFERENCE if arm == "A0" else root / arm
    cfg = read_json(folder / "config.json")
    lock = read_selection(folder)
    if read_json(folder / "split.json") != read_json(REFERENCE / "split.json"):
        raise ValueError(f"{arm}: cannot compare different splits")
    ckpt = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    if arm == "A0":
        if ckpt["epoch"] != lock["epoch"]:
            raise ValueError("A0: selected epoch mismatch")
        completed, reason = cfg["epochs"], "max_epochs"
        with (folder / "metrics.csv").open(newline="") as f:
            seconds = sum(float(row["seconds"]) for row in csv.DictReader(f))
    else:
        if (cfg["arm"] != arm or lock["config_sha256"] != sha256(folder / "config.json")
                or lock["split_sha256"] != sha256(folder / "split.json")):
            raise ValueError(f"{arm}: training lock mismatch")
        last = torch.load(folder / "last.pt", map_location="cpu", weights_only=True)
        completed, reason = validate_completion(cfg, lock, last, ckpt)
        seconds = last["seconds"]
    if arm in ("A0", "A", "B"):
        model = FastCifarResNet(cfg["widths"], pooling=cfg.get("pooling", "floor"))
    else:
        from shake26 import Shake26
        model = Shake26(width=40 if arm == "E" else 32)
    params = sum(p.numel() for p in model.parameters())
    if params > 5_000_000 or params != (cfg["parameters"] if arm == "A0" else ckpt["params"]):
        raise ValueError(f"{arm}: invalid parameter count: {params}")
    model.load_state_dict(ckpt["model"], strict=True)
    info = dict(arm=arm, checkpoint=str(folder / "best.pt"), checkpoint_sha256=lock["checkpoint_sha256"],
                config_sha256=sha256(folder / "config.json"), split_sha256=sha256(folder / "split.json"),
                selected_epoch=ckpt["epoch"], epochs=cfg["epochs"], seed=cfg["seed"], parameters=params,
                completed_epochs=completed, stop_reason=reason, early_stopping=cfg.get("early_stopping"),
                train_seconds=seconds, class_order=list(CLASS_NAMES), kaggle_private_accuracy=None)
    if cfg.get("early_stopping"):
        info.update(stale_checks=lock["stale_checks"],
                    eligible_epochs=[r["epoch"] for r in last["history"] if r["eligible"]])
    return model.eval().to("cuda", memory_format=torch.channels_last), cfg, info


def check_pairing(root, arms):
    """Do not label different seeds, training budgets or recipes as AA pairs."""
    for control, trial in (("A", "B"), ("C", "D")):
        if control in arms and trial in arms:
            a, b = (read_json(root / key / "config.json") for key in (control, trial))
            changed = {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)}
            if a["autoaugment"] or not b["autoaugment"] or changed - {"arm", "autoaugment", "policy"}:
                raise ValueError(f"Unpaired {control}/{trial} settings: {sorted(changed)}")


def benchmark(model, x):
    values = {}
    for name, tta in VIEWS.items():
        timings = []
        with inference_context(x.device):
            for step in range(25):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                evaluation_logits(model, x, tta).argmax(1)
                end.record()
                end.synchronize()
                if step >= 5:
                    timings.append(start.elapsed_time(end))
        values[name] = dict(batch_size=len(x), median_us_per_image=1000 * median(timings) / len(x),
                            images_per_second=1000 * len(x) / median(timings), batch_ms=timings)
    return values


def predict(model, images, cfg, tta, *, features=None):
    batches = []
    handle = None
    if features is not None:
        linear, = [m for m in model.modules() if isinstance(m, torch.nn.Linear)]
        handle = linear.register_forward_pre_hook(lambda _, args: features.append(args[0].float().cpu()))
    try:
        device = next(model.parameters()).device
        with inference_context(device):
            for x in images.split(EVAL_BATCH_SIZE):
                batch = normalize(x, device, cfg["mean"], cfg["std"])
                batches.append(evaluation_logits(model, batch, tta).cpu())
    finally:
        if handle is not None:
            handle.remove()
    z = torch.cat(batches)
    if z.shape != (len(images), 10) or not torch.isfinite(z).all():
        raise ValueError("Invalid logits")
    return z


def evaluate(output, model, cfg, info, data, masks, history, audits, competition):
    info["audits"] = audits
    info["device"] = torch.cuda.get_device_name()
    batch = normalize(data["validation"][0][:EVAL_BATCH_SIZE], torch.device("cuda"), cfg["mean"], cfg["std"])
    info["speed"] = benchmark(model, batch)
    info["scores"] = {}
    predictions = {}
    features = []
    for key, (x, y) in data.items():
        predictions[key] = {}
        info["scores"][key] = {}
        for view, tta in VIEWS.items():
            capture = features if key == "heldout" and not tta else None
            z = predict(model, x, cfg, tta, features=capture)
            predictions[key][view] = z.argmax(1)
            info["scores"][key][view] = scores(z, y)
            if key == "official":
                for label, mask in masks.items():
                    info["scores"].setdefault(label, {})[view] = scores(z[mask], y[mask])
        print(info["arm"], key, {v: s["top1"] for v, s in info["scores"][key].items()}, flush=True)
    if info["arm"] == "A0":
        info["official_replay_differences"] = int((predictions["official"]["six_view"] != history["accuracy"]).sum())

    test_x, columns, rows = competition
    pred = predict(model, test_x, cfg, 2).argmax(1)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Publish a complete evaluation once; re-runs reuse it, never overwrite submissions.
    with TemporaryDirectory(dir=output.parent) as tmp:
        work = Path(tmp)
        submission = work / "submission.csv"
        meta = export_submission(submission, columns, rows, [i for i, _ in rows], pred)
        if not torch.equal(read_predictions(submission, rows), pred):
            raise ValueError("Submission round trip failed")
        meta.update(path=str((output / submission.name).resolve()), template_sha256=sha256(TEMPLATE), tta=2,
                    checkpoint_sha256=info["checkpoint_sha256"])
        info["submission"] = meta
        write_report(work / "submission.csv.metadata.json", meta)
        # No external truth, competition IDs or images in this prediction cache.
        torch.save(dict(predictions=predictions, heldout_features=torch.cat(features)), work / "predictions.pt")
        info["predictions_sha256"] = sha256(work / "predictions.pt")
        write_report(work / "summary.json", info)
        work.rename(output)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--also", nargs="+", choices=ARMS, default=[], help="Other locked arms to score in this pass")
    args = parser.parse_args()
    torch.set_num_threads(min(8, torch.get_num_threads()))
    torch.backends.cudnn.benchmark_limit = 3
    # Match the original pixel-cosine audit even if training enabled TF32.
    torch.set_float32_matmul_precision("highest")
    requested = {arm: locked(args.root, arm) for arm in dict.fromkeys([args.arm, *args.also])}
    data, masks, history, audits, competition = datasets()
    summaries, cache = {}, {}
    for arm in ARMS:
        output = args.root / arm / "evaluation"
        if not output.exists():
            if arm in requested:
                evaluate(output, *requested[arm], data, masks, history, audits, competition)
            elif arm == "A0":
                evaluate(output, *locked(args.root, arm), data, masks, history, audits, competition)
            else:
                continue
        summary = read_json(output / "summary.json")
        folder = REFERENCE if arm == "A0" else args.root / arm
        if (summary["arm"] != arm or summary["audits"] != audits
                or summary["checkpoint_sha256"] != sha256(folder / "best.pt")
                or summary["config_sha256"] != sha256(folder / "config.json")
                or summary["split_sha256"] != sha256(folder / "split.json")
                or summary["predictions_sha256"] != sha256(output / "predictions.pt")
                or summary["submission"]["sha256"] != sha256(output / "submission.csv")):
            raise ValueError(f"{arm}: evaluation provenance mismatch")
        summaries[arm] = summary
        cache[arm] = torch.load(output / "predictions.pt", map_location="cpu", weights_only=True)
    check_pairing(args.root, summaries)
    compare(args.root, summaries, cache, data, masks, history)


if __name__ == "__main__":
    main()
