"""Compare locked Airbench runs on the same development validation split."""

import argparse
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch.nn import functional as F

from accuracy_data import load_data
from data import CLASS_NAMES
from fast_cifar import evaluation_logits
from train_accuracy import EVAL_BATCH_SIZE, build_model, inference_context, normalize, read_json, read_selection, sha256


VIEWS = {"single_view": 0, "six_view": 2}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True, help="Locked reference run for the support cohort")
    parser.add_argument("--runs", type=Path, nargs="+", required=True, help="Locked candidate run directories")
    parser.add_argument("--output", type=Path, required=True, help="Destination for the paired comparison JSON")
    parser.add_argument("--target-like-config", type=Path, help="Optional config containing 625 frozen development IDs")
    args = parser.parse_args(argv)
    if args.output.suffix.lower() != ".json":
        parser.error("--output must be a .json path")
    return args


def load_model(run, config, device):
    selection = read_selection(run)
    checkpoint = run / "best.pt"
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if weights["epoch"] != selection["epoch"]:
        raise ValueError(f"Checkpoint epoch does not match locked selection: {run}")
    if config.get("blocks") is not None or config["tta"] != 2:
        raise ValueError(f"Expected a six-view Airbench run: {run}")
    model, parameters = build_model(config["widths"], device, pooling=config.get("pooling", "floor"))
    if parameters != config["parameters"]:
        raise ValueError(f"Model does not match the recorded parameter count: {run}")
    model.load_state_dict(weights["model"])
    model.eval()
    return model, {
        "run": str(run), "checkpoint_sha256": selection["checkpoint_sha256"],
        "epoch": weights["epoch"], "parameters": parameters, "seed": config["seed"],
        "pooling": config.get("pooling", "floor"), "animal_loss": config.get("animal_loss", 0.0),
        "alternate_flip": config.get("alternate_flip", False),
    }


@torch.inference_mode()
def penultimate_features(model, images, config, device):
    """Extract a single, unaugmented feature vector at the classifier input."""
    features = []

    def collect(_module, inputs):
        features.append(inputs[0].float())

    handle = model.classifier.register_forward_pre_hook(collect)
    try:
        with inference_context(device):
            for batch in images.split(EVAL_BATCH_SIZE):
                model(normalize(batch, device, config["mean"], config["std"]))
    finally:
        handle.remove()
    return torch.cat(features)


def low_support_mask(fitting_features, development_features):
    """Freeze the least-supported decile by nearest centered cosine similarity."""
    center = fitting_features.mean(0)
    bank = F.normalize(fitting_features - center).T.contiguous()
    nearest = torch.cat([
        (F.normalize(batch - center) @ bank).amax(1)
        for batch in development_features.split(512)
    ]).cpu()
    count = max(1, len(nearest) // 10)
    mask = torch.zeros(len(nearest), dtype=torch.bool)
    mask[nearest.argsort(stable=True)[:count]] = True
    return mask


def target_like_mask(path, split_digest, val_ids):
    config = read_json(path)
    ids = config["target_like_dev_ids"]
    if not isinstance(ids, list) or any(type(identifier) is not int for identifier in ids):
        raise ValueError("Target-like validation IDs must be a list of integers")
    subset = set(ids)
    if config["split_sha256"] != split_digest or len(ids) != 625 or len(subset) != 625 or not subset.issubset(val_ids):
        raise ValueError("Target-like config must contain 625 unique IDs from the shared validation manifest")
    return torch.tensor([identifier in subset for identifier in val_ids], dtype=torch.bool)


def group_masks(targets, low_support):
    by_class = {name: targets == label for label, name in enumerate(CLASS_NAMES)}
    return {
        "validation": torch.ones_like(low_support),
        "low_support": low_support,
        "remaining_support": ~low_support,
        "cat_dog_bird": by_class["cat"] | by_class["dog"] | by_class["bird"],
        **by_class,
    }


@torch.inference_mode()
def predict_views(model, images, config, device):
    predictions = {view: [] for view in VIEWS}
    with inference_context(device):
        for batch in images.split(EVAL_BATCH_SIZE):
            inputs = normalize(batch, device, config["mean"], config["std"])
            for view, tta in VIEWS.items():
                predictions[view].append(evaluation_logits(model, inputs, tta=tta).argmax(1).cpu())
    return {view: torch.cat(batches) for view, batches in predictions.items()}


def summarize(predictions, targets, groups):
    num_classes = len(CLASS_NAMES)
    results = {}
    for view, prediction in predictions.items():
        correct = prediction == targets
        scores = {}
        for name, mask in groups.items():
            hits, total = int((correct & mask).sum()), int(mask.sum())
            scores[name] = {"correct": hits, "total": total, "accuracy": hits / total if total else None}
        confusion = torch.bincount(targets * num_classes + prediction, minlength=num_classes ** 2)
        results[view] = {"groups": scores, "confusion": confusion.reshape(num_classes, num_classes).tolist()}
    return results


def paired_exact_p(fixes, breaks):
    """Two-sided exact McNemar test on the discordant predictions only."""
    n = fixes + breaks
    tail = sum(math.comb(n, i) for i in range(min(fixes, breaks) + 1))
    return min(1.0, 2 * tail / 2**n)


def paired_deltas(reference, candidate, targets, groups):
    results = {}
    for view, reference_prediction in reference.items():
        before, after = reference_prediction == targets, candidate[view] == targets
        fixed, broken = ~before & after, before & ~after
        groups_by_view = {}
        for name, mask in groups.items():
            fixes, breaks, total = int((fixed & mask).sum()), int((broken & mask).sum()), int(mask.sum())
            groups_by_view[name] = {
                "total": total, "fixes": fixes, "breaks": breaks,
                "delta_pp": 100 * (fixes - breaks) / total if total else None,
                "paired_exact_p": paired_exact_p(fixes, breaks) if total else None,
            }
        results[view] = groups_by_view
    return results


def record_scores(row, predictions, targets, groups):
    row["scores"] = summarize(predictions, targets, groups)
    row["predictions"] = {view: labels.tolist() for view, labels in predictions.items()}
    scores = row["scores"]["six_view"]["groups"]
    focus = ("validation", "target_like", "low_support", "cat_dog_bird")
    details = [f"{name} {scores[name]['correct']}/{scores[name]['total']}" for name in focus if name in scores]
    print(f"{row['run']} | six-view | " + " | ".join(details), flush=True)


def write_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as temporary:
            temporary_path = Path(temporary.name)
            json.dump(report, temporary, ensure_ascii=False, indent=2)
            temporary.write("\n")
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def main(argv=None):
    args = parse_args(argv)
    run_paths = [args.reference, *args.runs]
    configs = [read_json(run / "config.json") for run in run_paths]
    reference_config = configs[0]
    protected = [
        run / name for run in run_paths for name in ("best.pt", "config.json", "selection.json", "split.json",
                                                    "holdout_result.json")
    ]
    if args.target_like_config is not None:
        protected.append(args.target_like_config)
    if args.output.resolve() in {path.resolve() for path in protected}:
        raise ValueError("Comparison output would overwrite a run input")

    manifest_path = args.reference / "split.json"
    split_digest = sha256(manifest_path)
    manifest = read_json(manifest_path)
    if any(sha256(run / "split.json") != split_digest for run in args.runs):
        raise ValueError("Reference and candidate runs must have identical split manifests")
    if any(config["split_seed"] != manifest["split_seed"] for config in configs):
        raise ValueError("A run's split seed does not match the manifest")
    if manifest["class_names"] != list(CLASS_NAMES):
        raise ValueError("Validation manifest does not match the CIFAR-10 label order")
    val_ids = manifest["val_ids"]
    target_like = None
    if args.target_like_config is not None:
        target_like = target_like_mask(args.target_like_config, split_digest, val_ids)

    torch.set_num_threads(min(8, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    reference_model, reference_run = load_model(args.reference, reference_config, device)
    (fitting_images, _), (val_images, val_targets), unused_holdout, observed = load_data(
        reference_config["images"], reference_config["labels"],
        split_seed=reference_config["split_seed"], cache_path=reference_config["cache"],
    )
    del unused_holdout
    if observed != manifest:
        raise ValueError("Current labeled image data or validation IDs differ from the recorded manifest")
    print(f"Computing shared low-support cohort with the frozen reference on {device}", flush=True)
    low_support = low_support_mask(
        penultimate_features(reference_model, fitting_images, reference_config, device),
        penultimate_features(reference_model, val_images, reference_config, device),
    )
    del fitting_images
    groups = group_masks(val_targets, low_support)
    if target_like is not None:
        groups["target_like"] = target_like
    reference_predictions = predict_views(reference_model, val_images, reference_config, device)
    record_scores(reference_run, reference_predictions, val_targets, groups)
    del reference_model

    candidates = []
    for run, config in zip(args.runs, configs[1:], strict=True):
        print(f"Scoring {run} on the shared development validation split", flush=True)
        model, row = load_model(run, config, device)
        predictions = predict_views(model, val_images, config, device)
        record_scores(row, predictions, val_targets, groups)
        row["paired_vs_reference"] = paired_deltas(reference_predictions, predictions, val_targets, groups)
        candidates.append(row)
    report = {
        "scope": "development_validation_only",
        "split_sha256": split_digest,
        "device": str(device),
        "classes": list(CLASS_NAMES),
        "validation_ids": val_ids,
        "low_support_method": "Reference single-view pre-classifier features, centered using the fitting mean; "
                              "lowest decile by maximum cosine to the normalized fitting features",
        "low_support_validation_ids": [identifier for identifier, keep in zip(val_ids, low_support, strict=True)
                                       if keep],
        "reference": reference_run,
        "candidates": candidates,
    }
    if target_like is not None:
        report["target_like"] = {
            "config": str(args.target_like_config),
            "config_sha256": sha256(args.target_like_config),
            "validation_ids": [identifier for identifier, keep in zip(val_ids, target_like, strict=True) if keep],
        }
    write_report(args.output, report)
    print(f"Wrote development-only comparison to {args.output}")


if __name__ == "__main__":
    main()
