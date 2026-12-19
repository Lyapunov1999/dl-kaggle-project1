"""Continue one course-trained 96-small, prioritizing shared in-sample errors."""

import argparse
from contextlib import contextmanager
import csv
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from audit_generalization import load_series
from benchmark_recipe import augment_view
from experiment import make_run_dir, write_json
from fast_cifar import augment_batch
from frozen_hard import metric
from mine_recent import RECENT, read_source
from score_airbench import predict_logits
from train_accuracy import read_json, sha256


def learning_rate(step, total, peak):
    return peak * (.02 + .98 * (1 + math.cos(math.pi * step / total)) / 2)


def cohorts(rows):
    missed = torch.tensor([int(r["clean_misses"]) for r in rows])
    hard = torch.tensor([int(r["oof_misses"]) >= 2 for r in rows])
    return {"training_hard": hard, "extreme": torch.tensor([r["extreme"] == "1" for r in rows]),
            "any_miss": missed > 0, "repeated": missed >= 2, "all_three": missed == 3,
            "unstable": torch.tensor([int(r["crop_misses_of_18"]) >= 5 for r in rows])}


def rival_targets(records, labels):
    """Most frequent wrong answer across the training-only out-of-fold snapshots."""
    votes = torch.tensor([[int(r[f"pred{epoch}"]) for epoch in (12, 15, 18)] for r in records])
    counts = F.one_hot(votes, 10).sum(1)
    counts.scatter_(1, labels[:, None], 0)
    amount, rival = counts.max(1)
    return rival, amount >= 2


def contrast_rival(logits, labels, rivals, mask):
    truth = logits.float().gather(1, labels[:, None]).squeeze(1)
    competitor = logits.float().gather(1, rivals[:, None]).squeeze(1)
    return F.softplus(1.5 + competitor - truth) * mask


def random_style(x, mean, std):
    """Draw a single photometric operation per image, in unnormalized RGB."""
    rgb = (x.float() * std + mean).clamp(0, 1)
    op = torch.randint(0, 6, (len(x), 1, 1, 1), device=x.device)
    amount = torch.rand(len(x), 1, 1, 1, device=x.device)
    gray = rgb.mean(1, keepdim=True)
    lo, hi = rgb.amin((2, 3), keepdim=True), rgb.amax((2, 3), keepdim=True)
    adjusted = torch.where(op == 0, gray, rgb)
    adjusted = torch.where(op == 1, (rgb - lo) / (hi - lo).clamp_min(.1), adjusted)
    adjusted = torch.where(op == 2, torch.where(rgb > .7, 1 - rgb, rgb), adjusted)
    adjusted = torch.where(op == 3, (rgb * 15).round() / 15, adjusted)
    adjusted = torch.where(op == 4, (1.7 * rgb - .7 * gray).clamp(0, 1), adjusted)
    return ((torch.lerp(rgb, adjusted, amount) - mean) / std).to(x.dtype)


@contextmanager
def sharpness_step(model, rho):
    """Temporarily perturb parameters along the gradient; keep only clean BN statistics."""
    params = [p for p in model.parameters() if p.grad is not None]
    if not params or not math.isfinite(rho) or rho <= 0:
        raise ValueError("SAM requires gradients and a positive, finite radius")
    # The scalar AMP scale cancels in the normalized gradient. Save the original
    # weights, rather than subtracting the update, for exact FP32 restoration.
    with torch.no_grad():
        norm = torch.stack([p.grad.norm() for p in params]).norm()
        if not torch.isfinite(norm):
            raise FloatingPointError("Non-finite gradient on first SAM pass")
        saved = [(t, t.clone()) for t in [*params, *model.buffers()]]
        scale = rho / norm.clamp_min(1e-12)
    try:
        with torch.no_grad():
            for p in params:
                p.add_(p.grad * scale)
        yield
    finally:
        with torch.no_grad():
            for t, original in saved:
                t.copy_(original)


def train(run, epochs, initial, peak, seed, *, invariance=False, fresh=False, sam=0.):
    from train_airbench import build_net, normalized, utils

    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark_limit = 3
    torch.manual_seed(seed)
    (x, y), (vx, vy), split, records = read_source()
    info = read_json(run / "baseline.json")
    path = run / "fit_diagnosis.csv"
    if (info["diagnosis_sha256"] != sha256(path) or read_json(run / "split.json") != split
            or info["split_sha256"] != sha256(run / "split.json")
            or info["models"][initial]["sha256"] != sha256(RECENT[initial] / "96-small/final.pt")):
        raise ValueError("Mining run changed")
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if [int(r["id"]) for r in rows] != split["train_ids"] or [int(r["true_label"]) for r in rows] != y.tolist():
        raise ValueError("Weights not aligned with images")
    groups = cohorts(rows)
    if invariance or sam:
        rivals, persistent = (t.cuda() for t in rival_targets(records, y))
        run = make_run_dir(run / ("sam" if sam else "fresh" if fresh else "invariance"))
        write_json(run / "split.json", split)
        print("Run:", run, flush=True)
    folder = run / "96-small"
    if folder.exists():
        raise ValueError("Run already contains a candidate")
    model, base = load_series(RECENT[initial], "96-small", info["split_sha256"])
    # FP32 master weights so small late updates are not rounded away; inference remains upstream FP16.
    model.float()
    model[0].bias.requires_grad_(False)
    pixels = normalized(x, base["mean"], base["std"])
    if fresh:
        torch.manual_seed(seed)
        model = build_net("96-small").float()
        utils.init_whitening_conv(model[0], pixels[:5000])
        mean, std = [torch.tensor(base[k], device="cuda").view(1, 3, 1, 1) for k in ("mean", "std")]
    target = y.cuda()
    w = torch.tensor([float(r["weight"]) for r in rows], device="cuda")
    # Substitute an unoccluded view for the most fragile examples within each batch.
    fragile = (groups["unstable"] | groups["any_miss"]).cuda()
    opt_groups = []
    for bn, rate in [(True, 32.), (False, 1.)]:
        params = [p for name, p in model.named_parameters() if p.requires_grad and ("norm" in name) == bn]
        opt_groups.append(dict(params=params, rate=rate))
    optimizer = torch.optim.SGD(opt_groups, lr=peak, momentum=.85, nesterov=True, fused=True)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)
    batch = 512
    steps = math.ceil(len(y) / batch) * epochs
    cfg = dict(base, refinement=dict(initial=initial, parent_sha256=info["models"][initial]["sha256"],
               seed=seed, epochs=epochs, steps=steps, batch=batch, peak_lr=peak,
               bn_scale=32, label_smoothing=.12, translate=3, cutout=8, fragile_cutout=0,
               diagnosis_sha256=info["diagnosis_sha256"]))
    if invariance:
        cfg["refinement"].update(rival_margin=1.5, rival_weight=.2, severity=.85,
                                 strong_fraction=.5, fade_last_epochs=6, persistent=int(persistent.sum()))
    if fresh:
        cfg["refinement"].update(initial="scratch", parent_sha256=None, translate=4, cutout=12,
                                 weight_ramp_epochs=10, random_style_fraction=.5, warmup_epochs=5)
    if sam:
        cfg["refinement"]["sam_radius"] = sam
    folder.mkdir()
    write_json(folder / "config.json", cfg)
    step, best = 0, None
    curve = []
    # Compare eligible snapshots only on the grouped development set. Official/test images are never loaded here.
    eval_model, _ = load_series(RECENT[initial], "96-small", info["split_sha256"])
    review = torch.stack(list(groups.values())).any(0)
    for epoch in range(1, epochs + 1):
        model.train()
        if fresh:
            model[0].bias.requires_grad_(epoch <= 3)
        for idx in torch.randperm(len(y), device="cuda").split(batch):
            rate = learning_rate(step, steps, peak)
            if fresh:
                rate *= min(1., .2 + .8 * step / (5 * math.ceil(len(y) / batch)))
            for group in optimizer.param_groups:
                group["lr"] = rate * group["rate"]
            # Keep context on borderline examples instead of hiding the object with Cutout.
            inputs = augment_batch(pixels[idx], cutout=12 if fresh else 8, translate=4 if fresh else 3)
            clean = pixels[idx] if epoch % 2 else pixels[idx].flip(-1)
            inputs = torch.where(fragile[idx, None, None, None], clean, inputs)
            if invariance:
                severity = .85 * min(1., (epochs - epoch) / 6.)
                n = len(idx) // 2
                inputs[:n] = augment_view(inputs[:n], severity=severity)
                if fresh and epoch <= epochs - 6:
                    inputs[n:] = random_style(inputs[n:], mean, std)
            def backward():
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = model(inputs.contiguous(memory_format=torch.channels_last))
                    ce = F.cross_entropy(logits, target[idx], reduction="none", label_smoothing=.12)
                    if invariance:
                        ce = ce + .2 * contrast_rival(logits, target[idx], rivals[idx], persistent[idx])
                    factor = min(1., epoch / 10) if fresh else 1.
                    loss = (ce * (1 + factor * (w[idx] - 1))).mean()
                scaler.scale(loss).backward()

            backward()
            if sam:
                with sharpness_step(model, sam):
                    backward()
            scaler.step(optimizer)
            scaler.update()
            step += 1
        if fresh and epoch < epochs - 12 and epoch % 5 != 0:
            continue
        eval_model.load_state_dict(model.state_dict())
        correct = predict_logits(eval_model, x[review], cfg).argmax(1) == y[review]
        measures = {k: metric(correct[m[review]]) for k, m in groups.items()}
        val = metric(predict_logits(eval_model, vx, cfg).argmax(1) == vy)
        eligible = all(m["meets_95"] for m in measures.values())
        score = (eligible, val["correct"], measures["training_hard"]["correct"])
        if best is None or score > best:
            best = score
            torch.save(dict(model=eval_model.state_dict(), config=cfg, epoch=epoch), folder / "final.pt")
        curve.append(dict(epoch=epoch, validation=val, **measures))
        write_json(run / "curve.json", curve)
        print(epoch, "val", val["correct"], {k: m["correct"] for k, m in measures.items()}, flush=True)
    checkpoint = torch.load(folder / "final.pt", map_location="cpu", weights_only=True)
    eval_model.load_state_dict(checkpoint["model"])
    preds = predict_logits(eval_model, x, cfg).argmax(1)
    hits = preds == y
    all_scores = {"train": metric(hits), **{k: metric(hits[m]) for k, m in groups.items()}}
    hard = groups["training_hard"]
    torch.manual_seed(973)
    crop_hits = []
    with torch.inference_mode():
        for _ in range(6):
            guessed = torch.cat([eval_model(augment_batch(b, cutout=0, translate=4)).argmax(1)
                                 for b in pixels.split(1024)]).cpu()
            crop_hits.append((guessed == y)[hard])
    all_scores["hard_crop_views"] = metric(torch.cat(crop_hits))
    with (run / "train_review.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[*rows[0], "new_prediction", "new_correct"])
        writer.writeheader()
        for i in review.nonzero().flatten().tolist():
            writer.writerow(dict(rows[i], new_prediction=int(preds[i]), new_correct=int(hits[i])))
    selected = next(row for row in curve if row["epoch"] == checkpoint["epoch"])
    result = dict(checkpoint_sha256=sha256(folder / "final.pt"), epoch=checkpoint["epoch"],
                  validation=selected["validation"], **all_scores)
    write_json(run / "training_scores.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--initial", choices=tuple(RECENT), default="control")
    parser.add_argument("--peak", type=float, default=.025)
    parser.add_argument("--seed", type=int, default=3077)
    parser.add_argument("--invariance", action="store_true")
    parser.add_argument("--fresh", action="store_true", help="Reset all weights and add random photometric views")
    parser.add_argument("--sam", type=float, default=0., help="SAM L2 radius, zero for regular SGD")
    args = parser.parse_args()
    train(args.run, args.epochs, args.initial, args.peak, args.seed, invariance=args.invariance or args.fresh,
          fresh=args.fresh, sam=args.sam)
