"""Estimate complementarity on grouped development only, then distill on training images only."""

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from audit_generalization import load_series
from compare_accuracy import paired_deltas, write_report
from mine_recent import OOF, read_source
from score_airbench import accuracy, predict_logits
from train_accuracy import read_json, sha256


def mentors(roots, digest):
    models, settings, fingerprints = [], [], []
    for root in roots:
        cfg = read_json(root / "96-small/config.json")
        fingerprint = sha256(root / "96-small/final.pt")
        if (sha256(root / "split.json") != digest or cfg["parameters"] != 4_846_648
                or fingerprint != read_json(root / "training_scores.json")["checkpoint_sha256"]
                or fingerprint in fingerprints):
            raise ValueError("Teachers must have distinct, locked weights on the same training partition")
        if settings and any(cfg[k] != settings[0][k] for k in ("mean", "std", "widths", "tta")):
            raise ValueError("Teacher preprocessing mismatch")
        model, _ = load_series(root, "96-small", digest)
        models.append(model.eval().requires_grad_(False))
        settings.append(cfg)
        fingerprints.append(fingerprint)
    return models, settings, fingerprints


def soft_loss(student, teachers, labels, temperature=2.):
    """Average only correct mentors on the identical view. Zero KL if neither is correct."""
    logits = F.log_softmax(student.float() / temperature, 1)
    evidence = torch.stack([t.detach().float() for t in teachers])
    valid = evidence.argmax(2) == labels[None]
    count = valid.sum(0)
    prob = (F.softmax(evidence / temperature, 2) * valid[:, :, None]).sum(0) / count[:, None].clamp_min(1)
    loss = F.kl_div(logits, prob, reduction="none").sum(1) * temperature**2
    return loss, count


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teachers", required=True, type=Path, nargs=2)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.suffix != ".json" or args.output.exists():
        parser.error("Choose a new JSON path")
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark_limit = 3
    _, (vx, vy), split, _ = read_source()
    digest = sha256(OOF / "split.json")
    panel = read_json(args.panel)
    if (sha256(args.panel) != read_json(args.panel.parent / "lock.json")["panel_sha256"]
            or panel["split_sha256"] != digest or panel["val_ids"] != split["val_ids"]):
        raise ValueError("Wrong development panel")
    hard = (torch.tensor(list(panel["predictions"].values())) != vy).sum(0) >= 2
    if torch.tensor(split["val_ids"])[hard].tolist() != panel["hard_ids"] or hard.sum() != 120:
        raise ValueError("Historical development panel changed")
    models, settings, fingerprints = mentors(args.teachers, digest)
    a, b = [predict_logits(net, vx, cfg) for net, cfg in zip(models, settings, strict=True)]
    predictions = {"first": a.argmax(1), "second": b.argmax(1), "average": (a + b).argmax(1)}
    for key, root in zip(("first", "second"), args.teachers, strict=True):
        if int((predictions[key] == vy).sum()) != read_json(root / "training_scores.json")["validation"]["correct"]:
            raise ValueError(f"Could not reproduce teacher {key}")
    groups = {"overall": torch.ones_like(hard), "hard": hard, "other": ~hard}
    result = {"teacher_sha256": fingerprints, "split_sha256": digest,
              "scope": "grouped development only; two-model average is not a submission"}
    for key, mask in groups.items():
        result[key] = {name: accuracy((p == vy)[mask]) for name, p in predictions.items()}
        result[key]["either_correct"] = int((((a.argmax(1) == vy) | (b.argmax(1) == vy)) & mask).sum())
        result[key]["disagree"] = int(((a.argmax(1) != b.argmax(1)) & mask).sum())
    result["average_vs_first"] = paired_deltas({"tta": predictions["first"]}, {"tta": predictions["average"]},
                                              vy, groups)["tta"]
    write_report(args.output, result)
    print(result)


if __name__ == "__main__":
    main()
