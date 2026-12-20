"""Training-only quarter-turn task on existing channels. No new inference modules."""

from contextlib import contextmanager
from pathlib import Path
import argparse

import torch
from torch import nn


def rotation_batch(inputs):
    views = torch.cat([inputs.rot90(k, (2, 3)) for k in range(4)])
    targets = torch.arange(4, device=inputs.device).repeat_interleave(len(inputs))
    return views.contiguous(memory_format=torch.channels_last), targets


def rotation_scores(features):
    if features.ndim != 4 or features.size(1) % 4:
        raise ValueError("Expected NCHW features with four equal channel groups")
    means = features.float().mean((2, 3)).reshape(len(features), 4, -1)
    # Preserve response scale as channels are pooled, without a learned projection.
    return means.sum(2) * (4. / means.size(2)**.5)


@contextmanager
def auxiliary_batch_stats(trunk):
    norms = [module for module in trunk.modules() if isinstance(module, nn.BatchNorm2d)]
    if any(not module.training for module in norms):
        raise ValueError("Auxiliary pass is for training only")
    flags = [module.track_running_stats for module in norms]
    try:
        for module in norms:
            module.track_running_stats = False
        yield
    finally:
        for module, flag in zip(norms, flags, strict=True):
            module.track_running_stats = flag


@torch.inference_mode()
def probe(root, panel_path):
    """Post-lock, measure orientation and category correctness on grouped development images."""
    from audit_generalization import load_series
    from compare_accuracy import write_report
    from mine_recent import OOF, read_source
    from score_airbench import accuracy, predict_logits
    from train_accuracy import read_json, sha256
    from train_airbench import normalized

    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark_limit = 3
    _, (x, y), split, _ = read_source()
    digest = sha256(OOF / "split.json")
    panel = read_json(panel_path)
    locked = read_json(root / "training_scores.json")
    if (sha256(root / "split.json") != digest or panel["split_sha256"] != digest
            or panel["val_ids"] != split["val_ids"]
            or sha256(panel_path) != read_json(panel_path.parent / "lock.json")["panel_sha256"]
            or sha256(root / "96-small/final.pt") != locked["checkpoint_sha256"]):
        raise ValueError("Checkpoint or panel mismatch")
    hard = (torch.tensor(list(panel["predictions"].values())) != y).sum(0) >= 2
    if torch.tensor(split["val_ids"])[hard].tolist() != panel["hard_ids"]:
        raise ValueError("Development labels changed")
    net, cfg = load_series(root, "96-small", digest)
    trunk = net[:4].eval()
    hits = []
    for batch in x.split(256):
        views, targets = rotation_batch(normalized(batch, cfg["mean"], cfg["std"]))
        hits.append((rotation_scores(trunk(views)).argmax(1) == targets).view(4, -1).cpu())
    turns = torch.cat(hits, 1)
    correct = predict_logits(net, x, cfg).argmax(1) == y
    if int(correct.sum()) != locked["validation"]["correct"]:
        raise ValueError("Validation results did not reproduce")
    results = {}
    for name, mask in (("all", torch.ones_like(hard)), ("hard", hard), ("rest", ~hard)):
        results[name] = dict(orientation=accuracy(turns[:, mask].flatten()),
                             all_four=accuracy(turns[:, mask].all(0)), classification=accuracy(correct[mask]))
    print(results)
    write_report(root / "orientation_probe.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", type=Path, required=True)
    parser.add_argument("--panel", type=Path, required=True)
    args = parser.parse_args()
    probe(args.trial, args.panel)
