"""Evaluate frozen Airbench checkpoints on disjoint images. Never train or download.

--official uses the original CIFAR-10 test batch (same source, not a natural
shift benchmark). --npz accepts the authors' CIFAR-10.2 train archive, used
here strictly for evaluation: https://github.com/modestyachts/cifar-10.2
"""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from pathlib import Path
import re

import numpy as np
import torch
from torch.nn import functional as F

from accuracy_data import load_data
from audit_generalization import load_series, support_masks
from compare_accuracy import paired_deltas, summarize, write_report
from data import CLASS_NAMES
from predict import TestImages, cifar_pixels, read_template, validate_image_ids
from score_airbench import predict_logits
from train_accuracy import read_json, sha256


def image_keys(images):
    """Canonical RGB content hash across both horizontal orientations."""
    for image in images.numpy():
        yield min(hashlib.sha256(x.tobytes()).digest() for x in (image, image[:, :, ::-1]))


def exact_filter(external, labeled, competition):
    banks = {"labeled": set(image_keys(labeled)), "competition": set(image_keys(competition)), "self": set()}
    removed = dict.fromkeys(banks, 0)
    kept = []
    for i, key in enumerate(image_keys(external)):
        for name, bank in banks.items():
            if key in bank:
                removed[name] += 1
                break
        else:
            kept.append(i)
            banks["self"].add(key)
    return torch.tensor(kept, dtype=torch.long), removed


def nearest_pixels(external, labeled, competition, device):
    """Exhaustive pixel cosine, channel-centered, vs both orientations and earlier external rows."""
    def unit(batch):
        x = batch.to(device=device, dtype=torch.float32)
        return F.normalize((x - x.mean((2, 3), keepdim=True)).flatten(1))

    # Use a single bank and flip the query instead of doubling resident memory.
    bank = torch.cat([unit(batch) for images in (labeled, competition, external)
                      for batch in images.split(1024)])
    a, b = len(labeled), len(labeled) + len(competition)
    positions = torch.arange(len(external), device=device)
    rows = []
    for start in range(0, len(external), 256):
        batch = external[start:start + 256]
        scores = unit(batch) @ bank.T
        torch.maximum(scores, unit(batch.flip(-1)) @ bank.T, out=scores)
        # Retain at most the first occurrence in any near-duplicate pair.
        scores[:, b:].masked_fill_(positions[None, :] >= positions[start:start + len(batch), None], -1.)
        rows.append(torch.stack([part.amax(1) for part in (scores[:, :a], scores[:, a:b], scores[:, b:])], 1))
    return torch.cat(rows).cpu()


def caption_class(captions):
    """High-consensus noun matches are weak labels, not annotations of the main subject."""
    terms = ("airplanes? | aeroplanes? | planes? | jets?", "cars? | automobiles?",
             "birds?", "cats? | kittens?", "deer", "dogs? | pupp(?:y|ies)", "frogs?",
             "horses?", "ships? | boats?", "trucks?")
    votes = Counter(i for caption in captions for i, term in enumerate(terms)
                    if re.search(r"\b(?:" + term.replace(" ", "") + r")\b", caption.lower()))
    if len(captions) == 5 and len(votes) == 1 and max(votes.values()) >= 4:
        return next(iter(votes))
    return None


def flickr_images(root):
    from PIL import Image, ImageOps
    captions = defaultdict(list)
    with (root / "captions.txt").open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            captions[row["image"]].append(row["caption"])
    pixels, crops, labels = [], [], []
    for name, descriptions in sorted(captions.items()):
        label = caption_class(descriptions)
        if label is not None:
            with Image.open(root / "Images" / Path(name).name) as image:
                rgb = image.convert("RGB")
                pixels.append(np.asarray(rgb.resize((32, 32), Image.Resampling.LANCZOS)))
                crops.append(np.asarray(ImageOps.fit(rgb, (32, 32), method=Image.Resampling.LANCZOS, bleed=.1)))
            labels.append(label)
    return np.stack(pixels), np.array(labels), np.stack(crops)


def independent_images(source, labeled, competition, device, flickr=None):
    crop_images = None
    if flickr is not None:
        path = flickr / "captions.txt"
        description = "Flickr8k, 4/5 caption consensus only; weak labels, not a balanced classification test"
        pixels, targets, crops = flickr_images(flickr)
    elif source is None:
        from torchvision.datasets import CIFAR10
        dataset = CIFAR10(root="data", train=False, download=False)
        if tuple(dataset.classes) != tuple(CLASS_NAMES):
            raise ValueError("Unexpected official CIFAR-10 class order")
        path = Path("data/cifar-10-batches-py/test_batch")
        description = "Official CIFAR-10 test split; same source as course training, not private leaderboard"
        pixels = dataset.data
    else:
        path = source
        description = "CIFAR-10.2 train split; external evaluation only, not private leaderboard"
        with np.load(path, allow_pickle=False) as archive:
            pixels = archive["images"]
    if pixels.shape[1:] != (32, 32, 3) or pixels.dtype != np.uint8 or (flickr is None and len(pixels) != 10000):
        raise ValueError(f"Unexpected RGB image array in {path}")
    external = torch.from_numpy(pixels).permute(0, 3, 1, 2)
    indices, removed = exact_filter(external, labeled, competition)
    if not len(indices):
        raise ValueError("No novel images after exact/flip exclusion")
    nearest = nearest_pixels(external[indices], labeled, competition, device)
    keep = nearest.amax(1) < .95
    if not keep.any():
        raise ValueError("No novel images after near-duplicate exclusion")
    selected = indices[keep]
    if flickr is not None:
        crop_images = torch.from_numpy(crops).permute(0, 3, 1, 2)[selected]
    # Select labels only after the pixel-only duplicate audit. Never export per-image labels.
    if flickr is None and source is None:
        targets = np.asarray(dataset.targets)
    elif source is not None:
        with np.load(path, allow_pickle=False) as archive:
            targets = archive["labels"]
    if targets.shape not in ((len(pixels),), (len(pixels), 1)) or targets.dtype.kind not in "iu":
        raise ValueError("Expected one integer label per image")
    y = torch.from_numpy(targets.reshape(-1).astype(np.int64))[selected]
    if not ((y >= 0) & (y < len(CLASS_NAMES))).all():
        raise ValueError("Out-of-range external label")
    audit = {
        "source": description, "path": str(path), "sha256": sha256(path),
        "retained_pixels_sha256": hashlib.sha256(external[selected].numpy().tobytes()).hexdigest(),
        "input": len(external), "removed_exact_or_flip": removed,
        "near_rule": "Maximum channel-centered pixel cosine >= 0.95; includes flips and earlier external rows",
        "near_counts_may_overlap": dict(zip(removed, (nearest >= .95).sum(0).tolist())),
        "removed_near": int((~keep).sum()), "retained": len(selected),
        "retained_indices_sha256": hashlib.sha256(selected.numpy().tobytes()).hexdigest(),
        "competition_pixels_sha256": hashlib.sha256(competition.numpy().tobytes()).hexdigest(),
    }
    return external[selected], y, nearest[keep].amax(1) < .90, audit, crop_images


def error_pairs(confusion):
    pairs = [(count, CLASS_NAMES[i], CLASS_NAMES[j]) for i, row in enumerate(confusion)
             for j, count in enumerate(row) if i != j and count]
    return [{"true": a, "predicted": b, "count": count} for count, a, b in sorted(pairs, reverse=True)[:10]]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    data = parser.add_mutually_exclusive_group(required=True)
    data.add_argument("--official", action="store_true")
    data.add_argument("--npz", type=Path, help="Local CIFAR-10.2 train.npz")
    data.add_argument("--flickr", type=Path, help="Optional cached Flickr8k directory, weak labels only")
    parser.add_argument("--series", type=Path, required=True)
    parser.add_argument("--control", type=Path)
    parser.add_argument("--trial", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.suffix.lower() != ".json" or args.output.exists():
        parser.error("Choose a new .json output path")
    torch.set_num_threads(min(torch.get_num_threads(), 8))
    torch.backends.cudnn.benchmark_limit = 3
    train, val, holdout, manifest = load_data(cache_path="outputs/accuracy_pixels.pt")
    if manifest != read_json(args.series / "split.json"):
        raise ValueError("Original course images or split changed")
    for root in (args.control, args.trial):
        if root is not None:
            split = read_json(root / "split.json")
            if any(split[key] != manifest[key] for key in ("pixels_sha256", "samples_sha256", "class_names")):
                raise ValueError(f"Course images or label mapping changed: {root}")
    if args.control and args.trial and sha256(args.control / "split.json") != sha256(args.trial / "split.json"):
        raise ValueError("Control and rebalanced runs used different training splits")
    test = TestImages("test_images", transform=cifar_pixels)
    validate_image_ids(test, read_template("sample_submission.csv")[1])
    competition = torch.stack([test[i] for i in range(len(test))])
    labeled = torch.cat((train[0], val[0], holdout[0]))
    images, labels, strict, audit, crops = independent_images(args.npz, labeled, competition, "cuda", args.flickr)
    print(audit, flush=True)
    groups = {"overall": torch.ones_like(strict), "stricter_cosine_below_0.90": strict,
              **{name: labels == i for i, name in enumerate(CLASS_NAMES)}}
    report = {"dataset": audit, "course_pixels_sha256": manifest["pixels_sha256"],
              "class_order": list(CLASS_NAMES), "tta": 2, "models": {}, "paired": {}}
    predictions = {}
    for name, root, variant in [("96", args.series, "96"), ("96-small", args.series, "96-small"),
                                ("control", args.control, "96-small"), ("trial", args.trial, "96-small")]:
        if root is None:
            continue
        digest = sha256(root / "split.json")
        model, cfg = load_series(root, variant, digest)
        if name == "96":
            # Fix one reference cutoff on the original validation split; no external labels used.
            _, low = support_masks(model, cfg, train[0], val[0], images)
            groups.update(low_support_96=low, remaining_support_96=~low)
        predictions[name] = {"tta": predict_logits(model, images, cfg).argmax(1)}
        scores = summarize(predictions[name], labels, groups)["tta"]
        report["models"][name] = {
            "run": str(root), "checkpoint_sha256": sha256(root / variant / "final.pt"),
            "split_sha256": digest, "parameters": cfg["parameters"], **scores,
            "top_confusions": error_pairs(scores["confusion"]),
        }
        if crops is not None:
            centered = {"tta": predict_logits(model, crops, cfg).argmax(1)}
            report["models"][name]["center_square_80pct"] = {
                "groups": summarize(centered, labels, groups)["tta"]["groups"],
                "vs_full_resize": paired_deltas(predictions[name], centered, labels, groups)["tta"],
            }
        for prior, before in predictions.items():
            if prior != name:
                report["paired"][f"{name}_vs_{prior}"] = paired_deltas(before, predictions[name], labels, groups)["tta"]
        print(name, scores["groups"]["overall"], scores["groups"]["low_support_96"], flush=True)
        del model
    write_report(args.output, report)


if __name__ == "__main__":
    main()
