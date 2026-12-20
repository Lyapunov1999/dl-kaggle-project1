"""Compare the specific Airbench submissions on validation; never score the final holdout."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import torch
from torch.nn import functional as F

from accuracy_data import load_data
from compare_accuracy import paired_deltas, write_report
from data import CLASS_NAMES
from predict import TestImages, cifar_pixels, read_template, validate_image_ids
from score_airbench import accuracy, predict_logits
from train_accuracy import read_json, sha256


def read_predictions(path, rows):
    with path.open(encoding="utf-8-sig", newline="") as file:
        records = list(csv.DictReader(file))
    if [r["id"] for r in records] != [s for _, s in rows]:
        raise ValueError(f"IDs do not match submission template: {path}")
    prediction = torch.tensor([int(r["label"]) for r in records])
    if not ((prediction >= 0) & (prediction < len(CLASS_NAMES))).all():
        raise ValueError(f"Invalid class: {path}")
    return prediction


def disagreement(predictions):
    votes = torch.stack(list(predictions.values()))
    return (votes != votes[0]).any(0)


def cohorts(ids, history, digest):
    if history["split_sha256"] != digest or history["validation_ids"] != ids:
        raise ValueError("Frozen validation IDs do not match this run")

    def mask(subset, size):
        frozen = set(subset)
        if len(frozen) != size or len(subset) != size or not frozen.issubset(ids):
            raise ValueError("Invalid cohort")
        return torch.tensor([i in frozen for i in ids])

    low = mask(history["low_support_validation_ids"], 250)
    return dict(validation=torch.ones(len(ids), dtype=torch.bool), low_support=low,
                remaining=~low, target_like=mask(history["target_like"]["validation_ids"], 625))


def load_series(run, variant, digest):
    from train_airbench import build_net

    folder = run / variant
    checkpoint = torch.load(folder / "final.pt", map_location="cpu", weights_only=True)
    cfg = checkpoint["config"]
    # The first geometry run saved view coordinates as tuples; JSON stores arrays.
    geometry = cfg.get("refinement", {}).get("geometry")
    if geometry and isinstance(geometry["views"], tuple):
        geometry["views"] = [list(view) for view in geometry["views"]]
    if (cfg != read_json(folder / "config.json") or cfg["variant"] != variant
            or cfg["split_sha256"] != digest or cfg["tta"] != 2):
        raise ValueError(f"Incompatible run: {folder}")
    model = build_net(variant)
    model.load_state_dict(checkpoint["model"])
    return model.eval(), cfg


def support_masks(model, cfg, train_x, val_x, comp_x):
    """Second coverage check, using original 96 rather than the historical feature extractor."""
    from train_airbench import normalized

    backbone = model[:-2]

    def features(images):
        return torch.cat([backbone(normalized(b, cfg["mean"], cfg["std"])).float()
                          for b in images.split(512)])

    train = features(train_x)
    center = train.mean(0)
    bank = F.normalize(train - center).T.contiguous()

    def similarities(images):
        return torch.cat([(F.normalize(b - center) @ bank).amax(1)
                          for b in features(images).split(512)]).cpu()

    dev = similarities(val_x)
    cutoff = dev.quantile(.1)
    return dev < cutoff, similarities(comp_x) < cutoff


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", type=Path, required=True)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--history", type=Path, default=Path("outputs/airbench_study/comparison.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.suffix != ".json" or args.output.exists():
        parser.error("Choose a new .json report path")
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark_limit = 3
    (train_x, _), (val_x, y), unused, split = load_data(cache_path="outputs/accuracy_pixels.pt")
    del unused
    source = args.series / "split.json"
    digest = sha256(source)
    if split != read_json(source):
        raise ValueError("Dataset changed since training")
    history = read_json(args.history)
    groups = cohorts(split["val_ids"], history, digest)
    _, rows = read_template("sample_submission.csv")
    images = TestImages("test_images", transform=cifar_pixels)
    validate_image_ids(images, rows)
    positions = {i: n for n, i in enumerate(images.ids)}
    comp_x = torch.stack([images[positions[i]] for i, _ in rows])
    scores = read_json(args.series / "scores.json")["models"]
    files = {"96": "submission_airbench96.csv", "96-small": "submission_airbench96-small.csv",
             "flip": "submission_airbench_flip_1409.csv", "reference": "submission_accuracy.csv"}
    comp = {name: read_predictions(Path(path), rows) for name, path in files.items()}
    flip = next(r for r in history["candidates"] if r["alternate_flip"] and r["seed"] == 1409)
    dev = {name: torch.tensor(record["predictions"]["six_view"])
           for name, record in [("flip", flip), ("reference", history["reference"])]}
    for name in ("96", "96-small"):
        if (sha256(Path(files[name])) != scores[name]["submission"]["sha256"]
                or sha256(args.series / name / "final.pt") != scores[name]["checkpoint_sha256"]):
            raise ValueError(f"Unexpected submission/checkpoint: {name}")
        model, cfg = load_series(args.series, name, digest)
        dev[name] = predict_logits(model, val_x, cfg).argmax(1)
        if not torch.equal(predict_logits(model, comp_x, cfg).argmax(1), comp[name]):
            raise ValueError(f"Predictions differ from CSV for {name}")
        if name == "96":
            groups["low_support_96"], comp_low = support_masks(model, cfg, train_x, val_x, comp_x)

    changed = disagreement(comp)
    disputed = disagreement(dev)
    all_wrong = torch.stack([v != y for v in dev.values()]).all(0)
    groups["four_disagree"] = disputed
    groups["four_all_wrong"] = all_wrong
    pairs = Counter("/".join(CLASS_NAMES[i] for i in sorted(set(votes)))
                    for votes in torch.stack(list(comp.values()))[:, changed].T.tolist())
    report = {
        "scope": "development validation and unlabeled competition only",
        "split_sha256": digest, "series": str(args.series),
        "submissions": {name: sha256(Path(path)) for name, path in files.items()},
        "validation": {"four_disagree": int(disputed.sum()), "four_all_wrong": int(all_wrong.sum()),
                       "unanimous_wrong": int((all_wrong & ~disputed).sum()),
                       "low_support_96_all_wrong": int((all_wrong & groups["low_support_96"]).sum())},
        "competition": {"count": len(rows), "four_disagree": int(changed.sum()),
                        "most_common_disputes": pairs.most_common(12), "low_support_96": int(comp_low.sum()),
                        "low_support_96_disagree": int((comp_low & changed).sum())},
    }
    if args.candidate:
        model, other = load_series(args.candidate, "96-small", digest)
        if not other.get("regmixup_alpha") or any(other[k] != cfg[k] for k in cfg if k != "device"):
            raise ValueError("Candidate does not match 96-small training config")
        dev["regmixup"] = predict_logits(model, val_x, other).argmax(1)
        comp["regmixup"] = predict_logits(model, comp_x, other).argmax(1)
        report["candidate"] = {"run": str(args.candidate),
                               "sha256": sha256(args.candidate / "96-small/final.pt")}
    report["models"] = {}
    for name, prediction in dev.items():
        report["models"][name] = {
            "scores": {group: accuracy((prediction == y)[mask]) for group, mask in groups.items()},
            "vs_96_small": paired_deltas({"tta": dev["96-small"]}, {"tta": prediction}, y, groups)["tta"],
            "competition_changes_vs_96_small": int((comp[name] != comp["96-small"]).sum()),
        }
    write_report(args.output, report)
    print(report["validation"], report["competition"])
    for name, row in report["models"].items():
        print(name, {k: v["correct"] for k, v in row["scores"].items()})


if __name__ == "__main__":
    main()
