"""Matched rounds of class-balanced replay, nested remine, and validation-only selection."""
import argparse
import csv
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from audit_generalization import load_series
from data import CLASS_NAMES
from experiment import write_json
from fast_cifar import augment_batch
from finetune_mistakes import CAP, metrics, sample_stream
from mistake_pool import DIGEST, dataset, verify_oof
from refresh_folds import SOURCE, START, START_SHA, nested_predictions
from score_airbench import predict_logits
from train_accuracy import read_json, sha256


def checkpoint(root):
    return root / "96-small/final.pt"


def quotas(quota, focus):
    if focus and quota != 6:
        raise ValueError("Focused allocation matches the 60-error budget")
    return [4, 4, 10, 11, 4, 11, 4, 4, 4, 4] if focus else [quota] * 10


def batch_plan(y, pred, quota, steps, seed, focus=False):
    """40 examples per class; quota zero denotes uniform sampling from the entire class."""
    rng = torch.Generator().manual_seed(seed)
    streams = []
    counts = quotas(quota, focus)
    for k, count in enumerate(counts):
        idx = torch.where(y == k)[0]
        if not quota:
            streams.append(sample_stream(idx, 40, steps, rng))
        else:
            correct = pred[idx] == k
            streams.append(sample_stream(idx[correct], 40 - count, steps, rng))
            streams.append(sample_stream(idx[~correct], count, steps, rng))
    shuffle = torch.rand((steps, 400), generator=torch.Generator().manual_seed(seed + 100)).argsort(1)
    draw = torch.cat(streams, dim=1).gather(1, shuffle)
    freq = draw.flatten().bincount(minlength=len(y))
    mistakes = (pred != y)[draw]
    classes = F.one_hot(y[draw], 10)
    if ((draw.sort(1).values.diff(dim=1) == 0).any() or (classes.sum(1) != 40).any()
            or freq.max() > CAP or (quota and ((classes * mistakes[:, :, None]).sum(1) != torch.tensor(counts)).any())):
        raise ValueError("Invalid draw or cap exceeded")
    return draw, dict(max_draws=int(freq.max()), distinct=int((freq > 0).sum()),
                      mistakes=int(mistakes.sum()), per_class=40 * steps)


def paired_loss(z, y, rivals, penalty):
    loss = F.cross_entropy(z, y, label_smoothing=.12)
    if penalty:
        # Penalize the specific OOF confusion, never a test-derived or inferred test label.
        gap = z.gather(1, y[:, None]) - z.gather(1, rivals[:, None])
        loss = loss + penalty * ((y != rivals) * F.softplus(1. - gap.flatten())).mean()
    return loss


def tune(parent, output, train, pred, ids, settings, *, ordinary=False):
    from train_airbench import normalized, build_net

    model, cfg = load_series(parent, "96-small", DIGEST)
    model.float().requires_grad_(True).train()
    x, y = train
    steps, seed = settings["steps"], settings["seed"]
    quota = 0 if ordinary else settings["quota"]
    penalty = 0. if ordinary else settings["penalty"]
    focus = settings.get("focus", False) and not ordinary
    draw, audit = batch_plan(y, pred, quota, steps, seed, focus)
    folder = output / "96-small"
    folder.mkdir(parents=True)
    torch.save(ids[draw], folder / "draw_ids.pt")
    pixels = normalized(x, cfg["mean"], cfg["std"])
    labels, rivals = y.cuda(), pred.cuda()
    opt = torch.optim.SGD(model.parameters(), lr=settings["lr"], momentum=.85, nesterov=True)
    torch.manual_seed(seed)
    logs = []
    for step, idx in enumerate(draw.cuda()):
        rate = settings["lr"] * (.02 + .49 * (1 + math.cos(math.pi * step / max(1, steps - 1))))
        opt.param_groups[0]["lr"] = rate
        opt.zero_grad(set_to_none=True)
        batch = augment_batch(pixels[idx], translate=3, cutout=8)
        if settings["views"] == 2:
            batch = torch.cat([batch, augment_batch(pixels[idx], translate=2, cutout=0)])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = model(batch.float()).float()
        target = labels[idx].repeat(settings["views"])
        loss = paired_loss(z, target, rivals[idx].repeat(settings["views"]), penalty)
        if not torch.isfinite(loss):
            raise ValueError("Invalid loss")
        loss.backward()
        if step == 0 and any(p.grad is None for p in model.parameters()):
            raise ValueError("Disconnected layer")
        opt.step()
        logs.append((step + 1, rate, float(loss.detach())))
    with (folder / "metrics.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "lr", "loss"])
        w.writerows(logs)
    export = build_net("96-small")
    export.load_state_dict(model.state_dict())
    config = {k: cfg[k] for k in ("variant", "widths", "parameters", "mean", "std", "tta", "split_sha256")}
    config.update(parent_sha256=sha256(checkpoint(parent)), draw_sha256=sha256(folder / "draw_ids.pt"),
                  training=dict(settings, quota=quota, penalty=penalty, focus=focus), sampling=audit,
                  trainable=sum(p.numel() for p in model.parameters()))
    write_json(folder / "config.json", config)
    torch.save(dict(config=config, model=export.state_dict()), checkpoint(output))
    return export.eval(), config


def changes(y, before, after, mask=None):
    mask = torch.ones_like(y, dtype=torch.bool) if mask is None else mask
    good, now = before == y, after == y
    return dict(n=int(mask.sum()), correct=int((now & mask).sum()),
                fixed=int((~good & now & mask).sum()), broken=int((good & ~now & mask).sum()))


def transitions(path, ids, y, before, after):
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "truth", "before", "after", "fixed", "broken"])
        w.writerows(zip(ids.tolist(), y.tolist(), before.tolist(), after.tolist(),
                        ((before != y) & (after == y)).int().tolist(),
                        ((before == y) & (after != y)).int().tolist(), strict=True))
    return dict(all=changes(y, before, after),
                classes={name: changes(y, before, after, y == k) for k, name in enumerate(CLASS_NAMES)})


def validation(y, before, pred, hard):
    return dict(metrics=metrics(y, pred), all=changes(y, before, pred),
                difficult=changes(y, before, pred, hard), ordinary=changes(y, before, pred, ~hard),
                focus=changes(y, before, pred, torch.isin(y, torch.tensor([2, 3, 5]))))


def score_model(root, images):
    model, cfg = load_series(root, "96-small", DIGEST)
    return torch.cat([predict_logits(model, b, cfg).argmax(1) for b in images.split(4000)])


def pick(records):
    return max(records, key=lambda r: (r["difficult"]["correct"], r["metrics"]["worst_recall"],
                                       r["all"]["correct"]))


def run_round(run, number, quota, penalty, views, lr, focus=False):
    if (run / "selection.json").exists():
        raise ValueError("Selection already frozen")
    train, (vx, vy), split = dataset(run)
    x, y = train
    ids = torch.tensor(split["train_ids"])
    v_ids = torch.tensor(split["val_ids"])
    lock = read_json(run / "initial.json")
    if (lock["panel"] != sha256(run / "panel.json") or lock["pool"] != sha256(run / "initial/pool.pt")
            or sha256(checkpoint(START)) != START_SHA or lock["start"] != START_SHA):
        raise ValueError("Input lock changed")
    hard = torch.isin(v_ids, torch.tensor(read_json(run / "panel.json")["hard_ids"]))
    if int(hard.sum()) != 108:
        raise ValueError("Wrong dev panel")
    old, folds = verify_oof(SOURCE, y)
    init = torch.load(run / "initial/pool.pt", weights_only=True)
    if not torch.equal(init["folds"], folds):
        raise ValueError("Changed folds")
    prev = run / (f"round{number-1}" if number > 1 else "initial")
    parent = prev / "replay" if number > 1 else START
    if number == 1:
        before = init["before"]
        pool = old
        fingerprints = lock["shadows"]
    else:
        prev_summary = read_json(prev / "summary.json")
        if (sha256(prev / "oof.pt") != prev_summary["pool"] or
                sha256(checkpoint(parent)) != prev_summary["checkpoints"]["replay"]):
            raise ValueError("Previous round changed")
        pool = before = torch.load(prev / "oof.pt", weights_only=True)
        fingerprints = prev_summary["shadows"]
    subpools = [nested_predictions(folds, init["inner"], k) for k in range(3)]
    needed = torch.tensor(quotas(quota, focus)).clamp_min(quota)
    budgets = [int((a[a != b].bincount(minlength=10) * CAP // needed).min())
               for a, b in [(y, pool)] + [(y[folds != k], v) for k, v in enumerate(subpools)]]
    settings = dict(steps=min(90, budgets[0]), quota=quota, penalty=penalty, views=views, lr=lr,
                    seed=1711 + number, focus=focus)
    folder = run / f"round{number}"
    folder.mkdir()
    write_json(folder / "settings.json", settings)
    print("Round", number, settings, flush=True)
    base = score_model(parent, vx)
    dev = {"parent": base}
    arms = [("balanced", parent), ("replay", parent)]
    if focus:
        arms.append(("equal_quota", parent))
    elif quota > 6:
        arms.append(("quota15", parent))
    if penalty:
        arms.append(("no_margin", parent))
    if views == 2:
        arms.append(("one_view", parent))
    if number > 1:
        previous_control = prev / ("balanced" if number == 2 else "uniform_path")
        if sha256(checkpoint(previous_control)) != prev_summary["checkpoints"][previous_control.name]:
            raise ValueError("Previous control changed")
        arms.append(("uniform_path", previous_control))
    for arm, start in arms:
        recipe = dict(settings)
        if arm == "equal_quota":
            recipe["focus"] = False
        if arm == "quota15":
            recipe["quota"] = 6
        if arm == "no_margin":
            recipe["penalty"] = 0.
        if arm == "one_view":
            recipe["views"] = 1
        net, cfg = tune(start, folder / arm, train, pool, ids, recipe, ordinary=arm in ("balanced", "uniform_path"))
        dev[arm] = predict_logits(net, vx, cfg).argmax(1)
        del net
    val = {k: validation(vy, base, pred, hard) for k, pred in dev.items()}
    val["vs_control"] = validation(vy, dev["balanced"], dev["replay"], hard)
    with (folder / "validation.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "truth", "hard", *dev])
        w.writerows(zip(v_ids.tolist(), vy.tolist(), hard.int().tolist(), *(p.tolist() for p in dev.values()), strict=True))
    write_json(folder / "validation.json", val)
    for key, v in val.items():
        print(key, v["all"], v["difficult"], v["metrics"]["worst_recall"], v["focus"], flush=True)
    # Separately measure memorization, never use the in-sample predictions to refresh the pool.
    fit_before = score_model(parent, x) if number == 1 else torch.load(prev / "fit.pt", weights_only=True)
    fit_after = score_model(folder / "replay", x)
    torch.save(fit_after, folder / "fit.pt")
    fit_changes = transitions(folder / "fit.csv", ids, y, fit_before, fit_after)
    new = torch.full_like(y, -1)
    shadows = {}
    for k in range(3):
        key = f"outer{k}"
        keep = folds != k
        if sha256(checkpoint(prev / key)) != fingerprints[key]:
            raise ValueError("Fold model changed")
        # Each shadow's budget depends only on examples in its own two training folds.
        local = dict(settings, steps=min(90, budgets[k + 1]))
        net, cfg = tune(prev / key, folder / key, (x[keep], y[keep]), subpools[k], ids[keep], local)
        new[~keep] = predict_logits(net, x[~keep], cfg).argmax(1)
        shadows[key] = sha256(checkpoint(folder / key))
        del net
    if (new < 0).any():
        raise ValueError("Incomplete remine")
    torch.save(new, folder / "oof.pt")
    update = transitions(folder / "oof.csv", ids, y, before, new)
    if number == 1:
        transitions(folder / "from_original.csv", ids, y, pool, new)
    result = dict(settings=settings, shadows=shadows, pool=sha256(folder / "oof.pt"), val=val,
                  fit=fit_changes, oof=update, pool_change=changes(y, pool, new),
                  previous_pool_errors=int((pool != y).sum()),
                  new_errors=int((new != y).sum()), checkpoints={k: sha256(checkpoint(folder / k)) for k, _ in arms})
    write_json(folder / "summary.json", result)
    print("OOF", update["all"], "fit", fit_changes["all"], flush=True)


def select(run):
    choices = []
    for folder in sorted(run.glob("round*")):
        summary = read_json(folder / "summary.json")
        record = summary["val"]["replay"]
        if sha256(checkpoint(folder / "replay")) != summary["checkpoints"]["replay"]:
            raise ValueError("Candidate changed")
        choices.append(dict(record, model=str(folder / "replay"), sha256=summary["checkpoints"]["replay"]))
    winner = pick(choices)
    selected = Path(winner["model"]).parent
    hashes = read_json(selected / "summary.json")["checkpoints"]
    controls = {arm: dict(model=str(selected / arm), sha256=hashes[arm])
                for arm in ("balanced", "uniform_path") if arm in hashes}
    with (run / "selection.json").open("x", encoding="utf-8") as f:
        json.dump(dict(model=winner["model"], sha256=winner["sha256"], candidates=choices, controls=controls,
                       criteria=["difficult correct", "worst recall", "total correct"]), f, indent=2)
    print("Selected:", winner["model"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--round", type=int, choices=range(1, 10))
    parser.add_argument("--quota", type=int, default=6, choices=range(1, 21))
    parser.add_argument("--penalty", type=float, default=0.)
    parser.add_argument("--views", type=int, choices=(1, 2), default=1)
    parser.add_argument("--lr", type=float, default=.02)
    parser.add_argument("--select", action="store_true")
    parser.add_argument("--focus", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark_limit = 3
    if args.select:
        select(args.run)
    elif args.round:
        run_round(args.run, args.round, args.quota, args.penalty, args.views, args.lr, args.focus)
    else:
        parser.error("Specify --round or --select")
