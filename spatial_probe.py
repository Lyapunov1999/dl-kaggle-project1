"""Check how much fixed checkpoints rely on one spatial response (single view, no adaptation)."""

import argparse
from pathlib import Path

import torch

from audit_generalization import load_series
from compare_accuracy import write_report
from mine_recent import OOF, read_source
from score_airbench import accuracy
from train_accuracy import read_json, sha256


def ablations(features):
    """Maximum per channel with each spatial position left out in turn."""
    flat = features.flatten(2)
    top, indices = flat.topk(2, dim=-1)
    positions = torch.arange(flat.size(2), device=flat.device)
    return torch.where(indices[:, :, :1] == positions, top[:, :, 1:], top[:, :, :1]).transpose(1, 2)


@torch.inference_mode()
def probe(root, splits):
    from train_airbench import normalized

    digest = sha256(OOF / "split.json")
    info = read_json(root / "training_scores.json")
    if sha256(root / "split.json") != digest or sha256(root / "96-small/final.pt") != info["checkpoint_sha256"]:
        raise ValueError("Checkpoint or split changed")
    net, cfg = load_series(root, "96-small", digest)
    body, head = net[:-4], net[-2:]
    result = {"checkpoint": info["checkpoint_sha256"]}
    for key, (images, y) in splits.items():
        clean, removed = [], []
        for batch in images.split(512):
            maps = body(normalized(batch, cfg["mean"], cfg["std"]))
            clean.append(head(maps.amax((2, 3))).argmax(-1).cpu())
            removed.append(head(ablations(maps)).argmax(-1).cpu())
        pred = torch.cat(clean)
        alt = torch.cat(removed)
        stable = (alt == pred[:, None]).all(1)
        result[key] = dict(original=accuracy(pred == y), robust=accuracy(stable & (pred == y)),
                           changed_at_least_once=int((~stable).sum()),
                           changed_if_correct=int((~stable & (pred == y)).sum()),
                           rescued_in_any_view=int(((pred != y) & (alt == y[:, None]).any(1)).sum()))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--trial", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(8)
    (x, y), dev, _, rows = read_source()
    hard = torch.tensor([int(row["wrong_count"]) >= 2 for row in rows])
    splits = {"cluster_validation": dev, "training_hard": (x[hard], y[hard])}
    report = {"base": probe(args.base, splits), "trial": probe(args.trial, splits)}
    write_report(args.trial / "spatial_probe.json", report)
    print(report)
