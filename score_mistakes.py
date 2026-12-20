"""Evaluate three locked checkpoints on the original 386 only after validation."""
import argparse
from pathlib import Path

import torch

from accuracy_data import load_data
from data import CLASS_NAMES
from experiment import write_json
from external_shift import independent_images
from finetune_mistakes import ARMS, compare, predictions
from frozen_hard import DEFAULT_AUDIT, LOCKED, read_frozen
from mistake_pool import DIGEST
from predict import TestImages, cifar_pixels, read_template, validate_image_ids
from score_distribution import check_split
from train_accuracy import read_json, sha256


def check_lock(run):
    lock = read_json(run / "validation.json")
    hashes = lock["checkpoints"]
    if (lock["split_sha256"] != DIGEST or sha256(run / "split.json") != DIGEST
            or hashes["baseline"] != read_json(run / "pool.json")["baseline_sha256"]):
        raise ValueError("Validation lock does not match the original run")
    settings = []
    for arm in ARMS:
        cfg = read_json(run / arm / "96-small/config.json")
        if cfg["arm"] != arm or cfg["split_sha256"] != DIGEST or cfg["tta"] != 2:
            raise ValueError("Inconsistent experiment or evaluation policy")
        if arm == "baseline":
            continue
        tuning = cfg["refinement"]
        if (tuning["parent_sha256"] != hashes["baseline"] or tuning["plan_sha256"] != sha256(run / "plans.pt")
                or tuning["oof_sha256"] != sha256(run / "oof.csv") or tuning["trainable"] != cfg["parameters"]):
            raise ValueError("Wrong fine-tuning parent, sampling plan, or frozen parameters")
        settings.append({k: v for k, v in tuning.items() if k not in ("draws", "parameter_update_l2")})
    if settings[0] != settings[1]:
        raise ValueError("Mismatched fine-tuning settings")
    return hashes


@torch.inference_mode()
def score(run):
    hashes = check_lock(run)
    train, val, held, manifest = load_data(cache_path="outputs/accuracy_pixels.pt")
    check_split(read_json(run / "split.json"), manifest)
    images = TestImages("test_images", transform=cifar_pixels)
    _, rows = read_template("sample_submission.csv")
    validate_image_ids(images, rows)
    positions = {key: i for i, key in enumerate(images.ids)}
    competition = torch.stack([images[positions[key]] for key, _ in rows])
    x, y, _, source, _ = independent_images(None, torch.cat([train[0], val[0], held[0]]), competition, "cuda")
    reference = read_json(DEFAULT_AUDIT / "summary.json")
    if reference["class_names"] != list(CLASS_NAMES) or reference["tta"] != 2:
        raise ValueError("Wrong audit labels or inference protocol")
    for key in ("sha256", "retained_indices_sha256", "retained_pixels_sha256", "competition_pixels_sha256"):
        if source[key] != reference["official_source"][key]:
            raise ValueError("Definition of the official test pool changed")
    # Predict all images in the original batch order. The mask is only for scoring.
    pred = predictions(run, x, hashes)
    _, _, hard = read_frozen(DEFAULT_AUDIT / "official.csv", range(len(y)), y)
    ids = torch.where(hard)[0].tolist()
    result = compare(run / "hard386.csv", ids, y[hard], {k: p[hard] for k, p in pred.items()})
    write_json(run / "hard386.json", dict(validation_sha256=sha256(run / "validation.json"),
               checkpoints=hashes, hard_ids_sha256=LOCKED["official"][1], source=source, scores=result))
    for arm in ARMS:
        print(arm, result[arm]["correct"], "/", len(ids))
    print(result["replay_vs_balanced"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark_limit = 3
    score(args.run)
