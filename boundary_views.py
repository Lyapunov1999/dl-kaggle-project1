"""Build a class-balanced bank of close-to-boundary training views for 96-small."""

import argparse
import csv
from pathlib import Path

import torch

from train_accuracy import read_json, sha256


def choose_rivals(clean_scores, labels, rivals, persistent):
    runner = clean_scores.scatter(1, labels[:, None], -torch.inf).argmax(1)
    return torch.where(persistent, rivals, runner)


def shift_toward_rival(model, rgb, y, rival, mean, std, steps=2):
    """Keep the original ground truth; move at most two RGB levels in each channel."""
    moved = rgb.float().detach()
    for _ in range(steps):
        moved.requires_grad_(True)
        logits = model(((moved / 255 - mean) / std).contiguous(memory_format=torch.channels_last)).float()
        gap = logits.gather(1, rival[:, None]) - logits.gather(1, y[:, None])
        grad = torch.autograd.grad(gap.sum(), moved, only_inputs=True)[0]
        moved = (moved.detach() + grad.sign()).clamp(0, 255)
    return moved


def choose_indices(labels, persistent, gap, cap):
    result = []
    for label in labels.unique():
        class_idx = (labels == label).nonzero().flatten()
        if len(class_idx) < cap:
            raise ValueError("Insufficient examples in class")
        sorted_idx = class_idx[gap[class_idx].argsort(stable=True)]
        order = persistent[sorted_idx].int().argsort(descending=True, stable=True)
        result.append(sorted_idx[order[:cap]])
    return torch.cat(result)


def mine_boundary(model, x, y, rivals, persistent, ids, run, cfg):
    from train_airbench import normalized
    model.eval()
    mean, std = [torch.tensor(cfg[key], device=y.device).view(1, 3, 1, 1) for key in ("mean", "std")]
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        scores = torch.cat([model(normalized(b, cfg["mean"], cfg["std"]).float()).float()
                            for b in x.split(512)])
    rival = choose_rivals(scores, y, rivals, persistent)
    gap = (scores.gather(1, y[:, None]) - scores.gather(1, rival[:, None])).flatten()
    choice = choose_indices(y, persistent, gap, cap=300)
    rgb = x[choice.cpu()].cuda().float()
    moved = torch.cat([shift_toward_rival(model, batch, t, r, mean, std)
                       for batch, t, r in zip(rgb.split(256), y[choice].split(256),
                                              rival[choice].split(256), strict=True)])
    if not torch.isfinite(moved).all() or (moved - rgb).abs().max() > 2:
        raise ValueError("Invalid boundary views")
    views = ((moved / 255 - mean) / std).half().contiguous(memory_format=torch.channels_last)
    with torch.no_grad():
        def infer(images):
            return torch.cat([model(batch.float()).argmax(1) for batch in images.split(256)])
        before = infer(((rgb / 255 - mean) / std).half())
        after = infer(views)
    path = run / "boundary.csv"
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "label", "rival", "repeated_rival", "before", "after"])
        writer.writerows(zip([ids[i] for i in choice.tolist()], y[choice].tolist(), rival[choice].tolist(),
                             persistent[choice].int().tolist(), before.tolist(), after.tolist(), strict=True))
    stats = dict(count=len(choice), per_class=300, max_rgb_levels=2, repeated=int(persistent[choice].sum()),
                 clean_correct=int((before == y[choice]).sum()), moved_correct=int((after == y[choice]).sum()),
                 flips=int(((before == y[choice]) & (after != y[choice])).sum()), sha256=sha256(path))
    print("Boundary views:", stats, flush=True)
    return choice, views, stats


def robustness_probe(trial, reference):
    """Post-lock, single-view development stress test. Do not use for selection."""
    from audit_generalization import load_series
    from compare_accuracy import write_report
    from mine_recent import OOF, RECENT, read_source
    from score_airbench import accuracy
    from train_airbench import normalized

    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark_limit = 3
    digest = sha256(OOF / "split.json")
    _, (vx, vy), _, _ = read_source()
    y = vy.cuda()
    source = RECENT["control"]
    parent, cfg = load_series(source, "96-small", digest)
    mean, std = [torch.tensor(cfg[k], device="cuda").view(1, 3, 1, 1) for k in ("mean", "std")]
    pixels = normalized(vx, cfg["mean"], cfg["std"])
    parent.float().requires_grad_(False)

    @torch.no_grad()
    def predict(model, inputs):
        return torch.cat([model(b.float().contiguous(memory_format=torch.channels_last))
                          for b in inputs.split(256)]).float()

    clean = predict(parent, pixels)
    rivals = clean.scatter(1, y[:, None], -torch.inf).argmax(1)
    rgb = vx.cuda().float()
    report = {"scope": "single-view grouped validation; same parent-generated perturbations",
              "parent_sha256": sha256(source / "96-small/final.pt")}
    fixed = None
    for key, path in (("parent", source), ("B", reference), ("trial", trial)):
        net, config = load_series(path, "96-small", digest)
        net.float().requires_grad_(False)
        fingerprint = sha256(path / "96-small/final.pt")
        if key != "parent" and (read_json(path / "training_scores.json")["checkpoint_sha256"] != fingerprint
                                or config["refinement"]["parent_sha256"] != report["parent_sha256"]):
            raise ValueError("Mismatched reference or trial")
        original = predict(net, pixels)
        rival = original.scatter(1, y[:, None], -torch.inf).argmax(1)
        changed = torch.cat([shift_toward_rival(net, part, t, r, mean, std)
                             for part, t, r in zip(rgb.split(256), y.split(256), rival.split(256), strict=True)])
        perturbed = ((changed / 255 - mean) / std).half()
        if fixed is None:
            if not torch.equal(rival, rivals):
                raise ValueError("Parent replay mismatch")
            fixed = perturbed
        report[key] = {"checkpoint_sha256": fingerprint, "clean": accuracy(original.argmax(1) == y),
                       "parent_views": accuracy(predict(net, fixed).argmax(1) == y),
                       "own_views": accuracy(predict(net, perturbed).argmax(1) == y)}
        print(key, report[key], flush=True)
    write_report(trial / "boundary_probe.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()
    robustness_probe(args.trial, args.reference)
