"""Score fixed-final Airbench checkpoints locally and export separate competition predictions."""

import argparse
import csv
from pathlib import Path
from types import SimpleNamespace

import torch

from accuracy_data import load_data
from compare_accuracy import target_like_mask, write_report
from data import CLASS_NAMES
from predict import TestImages, cifar_pixels, read_template, validate_image_ids
from train_accuracy import read_json, sha256


TTA = 2
TEMPLATE = Path("sample_submission.csv")


@torch.inference_mode()
def predict_logits(model, images, config):
    from train_airbench import normalized, utils

    # Use the same FP16 view weights and operation order as upstream validation.
    pixels = normalized(images, config["mean"], config["std"])
    loader = SimpleNamespace(images=pixels, normalize=torch.nn.Identity())
    logits = utils.infer(model, loader, tta_level=TTA)
    if logits.shape != (len(images), len(CLASS_NAMES)) or not torch.isfinite(logits).all():
        raise ValueError("Invalid Airbench logits")
    return logits.float().cpu()


def accuracy(correct):
    hits = int(correct.sum())
    return {"correct": hits, "total": len(correct), "accuracy": hits / len(correct)}


def estimate_unlabeled(val_logits, val_correct, target_logits):
    """Average Thresholded Confidence (Garg et al., ICLR 2022), not a leaderboard score.

    Calibrate the fraction above threshold to validation accuracy. Use the same
    threshold on the full unlabeled set. Ties get proportional weight.
    """
    errors = int((~val_correct).sum())
    estimates = {}
    for name, confidence in (
        ("max_probability", lambda p: p.amax(1)),
        ("negative_entropy", lambda p: torch.special.xlogy(p, p).sum(1)),
    ):
        dev = confidence(val_logits.softmax(1))
        target = confidence(target_logits.softmax(1))
        boundary = dev.kthvalue(min(errors + 1, len(dev))).values
        tied_weight = 1 - (errors - int((dev < boundary).sum())) / int((dev == boundary).sum())
        hits = int((target > boundary).sum()) + tied_weight * int((target == boundary).sum())
        estimates[name] = {"threshold": boundary.item(), "tie_weight": tied_weight,
                           "estimated_accuracy": hits / len(target)}
    return estimates


def export_submission(path, columns, rows, image_ids, predictions):
    by_id = dict(zip(image_ids, predictions.tolist(), strict=True))
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for image_id, literal_id in rows:
            writer.writerow({"id": literal_id, "label": by_id[image_id]})
    return {"path": str(path.resolve()), "sha256": sha256(path), "prediction_count": len(rows)}


def main(argv=None):
    from train_airbench import VARIANTS, build_net

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Run containing split.json and model directories")
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)
    parser.add_argument("--target-like-config", type=Path, help="Config containing 625 frozen validation IDs")
    args = parser.parse_args(argv)
    torch.set_num_threads(min(8, torch.get_num_threads()))
    torch.backends.cudnn.benchmark_limit = 3

    manifest_path = args.run / "split.json"
    manifest, digest = read_json(manifest_path), sha256(manifest_path)
    training, (val_x, val_y), (test_x, test_y), observed = load_data(
        split_seed=manifest["split_seed"], cache_path="outputs/accuracy_pixels.pt"
    )
    del training
    if observed != manifest:
        raise ValueError("Labeled images or split differ from the training manifest")
    target_like = None
    if args.target_like_config is not None:
        target_like = target_like_mask(args.target_like_config, digest, manifest["val_ids"])

    columns, rows = read_template(TEMPLATE)
    images = TestImages("test_images", transform=cifar_pixels)
    validate_image_ids(images, rows)
    competition_x = torch.stack([images[i] for i in range(len(images))])
    report_path = args.run / "scores.json"
    report = read_json(report_path) if report_path.exists() else {
        "split_sha256": digest, "tta": TTA, "kaggle_private_accuracy": None, "models": {},
    }
    if report["split_sha256"] != digest or report["tta"] != TTA:
        raise ValueError("Existing scores have a different split or inference policy")

    for variant in dict.fromkeys(args.variants):
        folder = args.run / variant
        path = folder / "final.pt"
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        config = checkpoint["config"]
        if (config["variant"] != variant or config["split_sha256"] != digest or config["tta"] != TTA
                or config != read_json(folder / "config.json")):
            raise ValueError(f"Checkpoint does not match run: {path}")
        model = build_net(variant)
        model.load_state_dict(checkpoint["model"])
        params = sum(p.numel() for p in model.parameters())
        if params != config["parameters"]:
            raise ValueError(f"Incorrect parameter count: {path}")
        fingerprint = sha256(path)
        prior = report["models"].get(variant)
        if prior and prior["checkpoint_sha256"] != fingerprint:
            raise ValueError(f"Checkpoint changed after holdout evaluation: {path}")
        val_logits = predict_logits(model, val_x, config)
        correct = val_logits.argmax(1) == val_y
        competition_logits = predict_logits(model, competition_x, config)
        scores = {
            "checkpoint_sha256": fingerprint, "parameters": params, "trainable": config["trainable"],
            "validation": accuracy(correct),
            "local_holdout": prior["local_holdout"] if prior else accuracy(
                predict_logits(model, test_x, config).argmax(1) == test_y),
            "unlabeled_competition_atc": estimate_unlabeled(val_logits, correct, competition_logits),
        }
        if target_like is not None:
            scores["target_like"] = accuracy(correct[target_like])
            scores["target_like_config_sha256"] = sha256(args.target_like_config)
            # Sanity check the estimator under a known shift within validation:
            # calibrate on the other 1,875 and hide the 625 labels from ATC.
            scores["target_like_atc_check"] = estimate_unlabeled(
                val_logits[~target_like], correct[~target_like], val_logits[target_like])
        output = folder / f"submission_airbench{variant}.csv"
        predictions = competition_logits.argmax(1)
        scores["submission"] = export_submission(output, columns, rows, images.ids, predictions)
        write_report(output.with_suffix(".csv.metadata.json"), {
            "checkpoint": {"path": str(path.resolve()), "sha256": fingerprint, "config": config},
            "sample_submission": {"path": str(TEMPLATE.resolve()), "sha256": sha256(TEMPLATE)},
            "class_names": list(CLASS_NAMES), "tta": TTA, **scores,
        })
        report["models"][variant] = scores
        write_report(report_path, report)
        print(f"Airbench {variant}: {scores}", flush=True)
        del model, checkpoint


if __name__ == "__main__":
    main()
