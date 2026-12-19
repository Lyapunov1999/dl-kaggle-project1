"""Replay the grouped split and export a submission from the fixed rebalanced checkpoint."""

import argparse
from pathlib import Path

import torch

from accuracy_data import load_data
from audit_generalization import load_series, read_predictions, support_masks
from compare_accuracy import paired_deltas, summarize, write_report
from data import CLASS_NAMES
from predict import TestImages, cifar_pixels, read_template, validate_image_ids
from score_airbench import export_submission, predict_logits
from train_accuracy import read_json, sha256


def check_split(split, old):
    for key in ("samples_sha256", "labels_sha256", "pixels_sha256", "class_names", "test_ids"):
        if split[key] != old[key]:
            raise ValueError(f"Source or locked test changed: {key}")
    pool = old["train_ids"] + old["val_ids"]
    if sorted(split["train_ids"] + split["val_ids"]) != sorted(pool):
        raise ValueError("Missing, duplicated or unexpected IDs")
    if set(split["train_clusters"]) & set(split["val_clusters"]):
        raise ValueError("An appearance group spans training and validation")
    for part in ("train", "val"):
        if len(split[part + "_clusters"]) != len(split[part + "_ids"]):
            raise ValueError("Missing cluster assignments")


def replay(source_train, source_val, split, old):
    check_split(split, old)
    index = {key: i for i, key in enumerate(old["train_ids"] + old["val_ids"])}
    pool = tuple(torch.cat(parts) for parts in zip(source_train, source_val, strict=True))
    pairs = []
    for name, per_class in (("train", 4500), ("val", 250)):
        idx = torch.tensor([index[i] for i in split[name + "_ids"]])
        x, y = (part[idx] for part in pool)
        if y.bincount().tolist() != [per_class] * 10 or (torch.tensor(split[name + "_clusters"]) // 64 != y).any():
            raise ValueError(f"Unexpected class allocation in {name}")
        pairs.append((x, y))
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark_limit = 3
    run = args.run
    control = run / "control"
    trial = run / "rebalanced"
    source_train, source_val, (test_x, test_y), old = load_data(cache_path="outputs/accuracy_pixels.pt")
    split = read_json(control / "split.json")
    digest = sha256(control / "split.json")
    if sha256(trial / "split.json") != digest:
        raise ValueError("Runs used different splits")
    (train_x, train_y), (val_x, val_y) = replay(source_train, source_val, split, old)
    template = Path("sample_submission.csv")
    columns, rows = read_template(template)
    test = TestImages("test_images", transform=cifar_pixels)
    validate_image_ids(test, rows)
    competition = torch.stack([test[i] for i in range(len(test))])
    report = {"split_sha256": digest, "cluster_count_held_out": len(set(split["val_clusters"])),
              "overlap_with_previous_val": len(set(split["val_ids"]) & set(old["val_ids"])),
              "kaggle_private_accuracy": None, "models": {}}
    targets = torch.cat((val_y, test_y))
    groups = {"cluster_validation": torch.arange(len(targets)) < len(val_y),
              "random_holdout": torch.arange(len(targets)) >= len(val_y)}
    predictions = {}
    competition_predictions = {}
    for folder in (control, trial):
        model, cfg = load_series(folder, "96-small", digest)
        if cfg["parameters"] != 4_846_648 or cfg["steps"] != 1850:
            raise ValueError("Unexpected architecture or training budget")
        sampling = read_json(folder / "sampling.json")
        extra = sampling["additional_ids"]
        subset = set(extra)
        mask = torch.tensor([i in subset for i in split["train_ids"]])
        if len(extra) != len(subset) or train_y[mask].bincount().tolist() != [620] * 10:
            raise ValueError("Unexpected extra samples")
        if folder == control:
            base_cfg = cfg
            with torch.inference_mode():
                low_val, low_test = support_masks(model, cfg, train_x, val_x, test_x)
            groups["low_support_val"] = torch.cat((low_val, torch.zeros_like(low_test)))
            groups["low_support_holdout"] = torch.cat((torch.zeros_like(low_val), low_test))
        elif (cfg != base_cfg or sampling["reference_sha256"] != sha256(control / "96-small/final.pt")):
            raise ValueError("Inconsistent configuration or sampling reference")
        pred = torch.cat([predict_logits(model, x, cfg).argmax(1) for x in (val_x, test_x)])
        predictions[folder.name] = {"tta": pred}
        competition_predictions[folder.name] = predict_logits(model, competition, cfg).argmax(1)
        scores = summarize(predictions[folder.name], targets, groups)["tta"]["groups"]
        report["models"][folder.name] = {
            "checkpoint_sha256": sha256(folder / "96-small/final.pt"),
            "sampling_sha256": sha256(folder / "sampling.json"), "scores": scores,
        }
        print(folder.name, scores, flush=True)
    report["paired"] = paired_deltas(predictions["control"], predictions["rebalanced"], targets, groups)["tta"]
    # Both schedules are locked in advance; do not select a winner on test or external scores.
    report["competition_changed"] = int((competition_predictions["control"] !=
                                         competition_predictions["rebalanced"]).sum())
    for name, competition_pred in competition_predictions.items():
        output = run / f"submission_airbench96_small_{name}.csv"
        submission = export_submission(output, columns, rows, test.ids, competition_pred)
        by_id = dict(zip(test.ids, competition_pred.tolist(), strict=True))
        if read_predictions(output, rows).tolist() != [by_id[i] for i, _ in rows]:
            raise ValueError("Submission round-trip failed")
        submission.update(checkpoint=str((run / name / "96-small/final.pt").resolve()),
                          checkpoint_sha256=report["models"][name]["checkpoint_sha256"],
                          template_sha256=sha256(template), class_names=list(CLASS_NAMES), tta=2)
        write_report(output.with_suffix(".csv.metadata.json"), dict(report, submission=submission))
        print(submission)
    write_report(run / "scores.json", report)


if __name__ == "__main__":
    main()
