"""Mine out-of-fold mistakes on the 45k fit split, then fit the unchanged Airbench 96-small."""

import argparse
import csv
import time
from collections import Counter
from pathlib import Path

import torch
from torch.nn import functional as F

from accuracy_data import load_data
from data import CLASS_NAMES
from experiment import make_run_dir, write_json
from score_distribution import replay
from train_accuracy import read_json, sha256, training_normalization


SNAPSHOTS = (12, 15, 18)
DEFAULT_CONTROL = Path("runs/distribution/20261219T214647Z_c58999c2/control")


def stratified_folds(labels, seed=882):
    gen = torch.Generator().manual_seed(seed)
    folds = torch.empty_like(labels)
    for label in labels.unique():
        idx = (labels == label).nonzero().flatten()
        folds[idx[torch.randperm(len(idx), generator=gen)]] = torch.arange(len(idx)) % 3
    return folds


def evidence(logits, y):
    # [snapshots, images, classes]. Use the true-class margin, not maximum confidence.
    truth = y[None, :, None].expand(len(logits), -1, 1)
    correct_logit = logits.gather(2, truth).squeeze(-1)
    rival = logits.scatter(2, truth, -torch.inf).amax(2)
    margin = correct_logit - rival
    missed = (logits.argmax(2) != y).sum(0)
    # Avoid putting the largest multiplier on possible mislabels or unrecognizable images.
    extreme = (missed == len(logits)) & (margin.max(0).values < -2.)
    multiplier = torch.ones_like(y, dtype=torch.float32)
    multiplier[(missed == 1) | (margin[-1] < 1.)] = 1.30
    multiplier[missed >= 2] = 1.70
    multiplier[extreme] = 1.
    return missed, margin, extreme, multiplier


def balance_weights(raw, labels, draw):
    # Preserve class mass on the exact 51,200 draws used by the previous control.
    totals = torch.bincount(labels[draw], weights=raw[draw])
    counts = torch.bincount(labels[draw])
    if (counts == 0).any() or (totals <= 0).any():
        raise ValueError("Every class must have positive weight")
    return raw * (counts / totals)[labels]


def train_one(pair, dev, cfg, output, *, weights=None, replay_views=None):
    from train_airbench import CourseLoader, build_net, utils

    torch.manual_seed(cfg["seed"])
    x, y = pair
    opt = cfg["opt"]
    mean, std = cfg["mean"], cfg["std"]
    loader = CourseLoader((x, torch.arange(len(y))), mean, std, opt["batch_size"], cfg["aug"])
    labels = y.cuda()
    if weights is not None:
        weights = weights.cuda()
    validation = CourseLoader(dev, mean, std, 2000)
    model = build_net("96-small")
    if sum(p.numel() for p in model.parameters()) != cfg["parameters"]:
        raise ValueError("Unexpected architecture")
    steps = len(loader) * int(opt["train_epochs"])
    if steps != cfg["steps"]:
        raise ValueError("Unexpected update count")
    # Summed-loss Nesterov, BN bias multiplier, schedule and Lookahead match Airbench 96.
    scale = 1024 * (1 + 1 / (1 - opt["momentum"]))
    lr = opt["lr"] / scale
    decay = opt["weight_decay"] * loader.batch_size / scale
    groups = []
    for norm, rate in [(True, lr * opt["bias_scaler"]), (False, lr)]:
        params = [p for k, p in model.named_parameters() if p.requires_grad and ("norm" in k) == norm]
        groups.append(dict(params=params, lr=rate, weight_decay=decay / rate))
    optimizer = torch.optim.SGD(groups, momentum=opt["momentum"], nesterov=True)
    warmup = int(cfg["lr_peak"] * steps)

    def multiplier(step):
        if step < warmup:
            return .2 + .8 * step / warmup
        return (steps - step) / (steps - warmup)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)
    average = utils.LookaheadState(model)
    utils.init_whitening_conv(model[0], loader.normalize(loader.images[:5000]))
    snapshots = []
    step = 0
    with output.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "loss", "augmented_acc", "val_tta", "seconds"])
        for epoch in range(1, int(opt["train_epochs"]) + 1):
            started = time.perf_counter()
            model.train()
            model[0].bias.requires_grad_(epoch <= opt["whiten_bias_epochs"])
            totals = torch.zeros(2, device="cuda")
            views = replay_views(loader, epoch) if replay_views is not None else None
            for images, index in loader:
                if views is not None:
                    slot = index - (len(y) - len(views))
                    images = torch.where((slot >= 0)[:, None, None, None], views[slot.clamp_min(0)], images)
                target = labels[index]
                optimizer.zero_grad(set_to_none=True)
                scores = model(images)
                losses = F.cross_entropy(scores, target, label_smoothing=opt["label_smoothing"], reduction="none")
                loss = losses.sum() if weights is None else (losses.float() * weights[index]).sum()
                loss.backward()
                optimizer.step()
                scheduler.step()
                step += 1
                if step % 5 == 0:
                    average.update(model, decay=.95 ** 5 * (step / steps) ** 3)
                if step == steps:
                    average.update(model, decay=1.)
                totals[0] += loss.detach()
                totals[1] += (scores.detach().argmax(1) == target).sum()
            if not torch.isfinite(totals).all():
                raise ValueError("Non-finite training loss")
            metrics = (totals / (len(loader) * loader.batch_size)).tolist()
            acc = None
            if (weights is None and epoch in SNAPSHOTS) or step == steps:
                logits = utils.infer(model, validation, tta_level=2).float().cpu()
                if not torch.isfinite(logits).all():
                    raise ValueError("Non-finite validation output")
                snapshots.append(logits)
                acc = (logits.argmax(1) == dev[1]).float().mean().item()
            writer.writerow([epoch, *metrics, acc, time.perf_counter() - started])
            file.flush()
            if epoch % 5 == 0 or acc is not None:
                print(output.stem, epoch, f"aug={metrics[1]:.2%}", f"val={acc}", flush=True)
    return model, torch.stack(snapshots)


def mine(training, cfg, run):
    x, y = training
    folds = stratified_folds(y)
    predictions = torch.empty(len(SNAPSHOTS), len(y), len(CLASS_NAMES))
    for fold in range(3):
        held = folds == fold
        pair = x[~held], y[~held]
        mean, std = training_normalization(pair[0])
        opt = dict(cfg["opt"], train_epochs=SNAPSHOTS[-1])
        settings = dict(cfg, opt=opt, seed=2026 + fold, mean=mean, std=std,
                        steps=SNAPSHOTS[-1] * (len(pair[1]) // opt["batch_size"]))
        print(f"OOF fold {fold}: fitting {len(pair[1])}, predicting {int(held.sum())}", flush=True)
        model, logits = train_one(pair, (x[held], y[held]), settings, run / f"fold{fold}.csv")
        del model
        predictions[:, held] = logits
        torch.save(dict(indices=held.nonzero().flatten(), logits=logits, config=settings), run / f"fold{fold}.pt")
    return predictions, folds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, default=DEFAULT_CONTROL)
    args = parser.parse_args()
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.benchmark_limit = 3
    run = make_run_dir(Path("runs/hard_examples"))
    print("Run:", run, flush=True)
    train, val, unused, old = load_data(cache_path="outputs/accuracy_pixels.pt")
    del unused
    split = read_json(args.control / "split.json")
    training, validation = replay(train, val, split, old)
    del train, val
    write_json(run / "split.json", split)
    cfg = read_json(args.control / "96-small/config.json")
    if cfg["split_sha256"] != sha256(run / "split.json") or cfg["variant"] != "96-small":
        raise ValueError("Wrong control")
    ids = split["train_ids"]
    lookup = {key: i for i, key in enumerate(ids)}
    extras = read_json(args.control / "sampling.json")["additional_ids"]
    draw = torch.tensor(list(range(len(ids))) + [lookup[key] for key in extras])
    x, y = training
    if len(draw) != 51200 or y[draw].bincount().tolist() != [5120] * 10:
        raise ValueError("Unbalanced control draw")
    logits, folds = mine(training, cfg, run)
    missed, margin, extreme, raw = evidence(logits, y)
    weights = balance_weights(raw, y, draw)
    with (run / "training_difficulty.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "filename", "true_label", "fold", "pred12", "pred15", "pred18",
                         "wrong_count", "last_margin", "extreme", "raw_multiplier", "weight", "draws_per_epoch"])
        votes = logits.argmax(2).T.tolist()
        draws = draw.bincount()
        for i, key in enumerate(ids):
            writer.writerow([key, f"train_{key:05d}.png", int(y[i]), int(folds[i]), *votes[i],
                             int(missed[i]), float(margin[-1, i]), int(extreme[i]), round(float(raw[i]), 2),
                             float(weights[i]), int(draws[i])])
    stats = dict(snapshot_epochs=list(SNAPSHOTS), misses=missed.bincount(minlength=4).tolist(),
                 strongly_wrong=int(extreme.sum()), seed=882, control=str(args.control),
                 repeat_by_class=dict(Counter(CLASS_NAMES[k] for k in y[missed >= 2].tolist())),
                 class_mass=torch.bincount(y[draw], weights=weights[draw].double()).tolist())
    write_json(run / "mining.json", stats)
    print(stats, flush=True)
    cfg.update(weighting="OOF 3-fold: repeat 1.70, occasional or borderline 1.30, extreme/other 1; normalize per class",
               training_difficulty_sha256=sha256(run / "training_difficulty.csv"),
               draw_sha256=sha256(args.control / "sampling.json"))
    folder = run / "96-small"
    folder.mkdir()
    write_json(folder / "config.json", cfg)
    model, _ = train_one((x[draw], y[draw]), validation, cfg, folder / "metrics.csv", weights=weights[draw])
    torch.save({"model": model.state_dict(), "config": cfg}, folder / "final.pt")
    print("Final weights:", folder / "final.pt", flush=True)


if __name__ == "__main__":
    main()
