"""Paired CIFAR study. No external data or scoring imports in the fitting path."""

import argparse
import csv
import math
import time
from itertools import count
from pathlib import Path
from types import SimpleNamespace

import torch

from accuracy_data import load_data
from experiment import write_json
from fast_cifar import Lookahead, initialize_whitening, make_optimizer
from train_accuracy import (build_model, inference_context, read_json, sha256, to_device,
                            train_epoch, training_normalization)


ARMS = ("A", "B", "C", "D", "E", "C0")
REFERENCE = Path("runs/accuracy/20261219T024519Z_bec509ad")
MAX_EPOCHS = 100
RULE = dict(interval=5, patience=5, min_delta_pp=.1, monitor="val_acc")


def recipe(arm):
    fast = arm in ("A", "B")
    original = arm == "C0"
    width = 40 if arm == "E" else 32
    cfg = dict(arm=arm, seed=2026, split_seed=42, epochs=MAX_EPOCHS,
               batch_size=512 if fast else (64 if original else 128),
               widths=[128, 256, 352] if fast else [width, width*2, width*4],
               optimizer="Nesterov SGD", momentum=.85 if fast else .9,
               lr=6.8 if fast else (.1 if original else .01),
               weight_decay=.012 if fast else (.0001 if original else .001),
               cutout=10 if fast else (0 if original else 16),
               autoaugment=arm in ("B", "D", "E"), crop_pad=4, flip=.5,
               policy="CIFAR-10 Table 7 after crop/flip, before cutout" if arm in ("B","D","E") else None,
               tta=2, selection="highest available five-epoch validation top1, earliest tie",
               early_stopping=RULE.copy(),
               memory_format="channels_last", drop_last=not fast)
    if fast:
        cfg.update(model="FastCifarResNet", pooling="floor", padding="reflect", amp="fp16",
                   schedule="fast_cifar.make_optimizer: linear 10% warmup then linear to 0",
                   weight_decay_units="fast_cifar per 1024, not SGD coefficient", bias_lr_factor=64,
                   whitening_images=4096, whitening_bias_epochs=3, label_smoothing=.2,
                   lookahead_interval=5, lookahead_weight="0.95**5 * progress**3",
                   cutout_mode="fully contained")
    else:
        cfg.update(model="Shake26", padding="constant normalized zero", amp="bf16",
                   schedule="matched prefix to epoch 70 then continuous per-step cosine to zero",
                   decay_start_epoch=70, prefix_phase=7/180, clip_norm=None if original else 5.,
                   cutout_mode="clipped at boundaries", shake="independent uniform per image/block/pass",
                   label_smoothing=0., blocks=[4, 4, 4])
    return cfg


def atomic(path, save):
    temp = path.with_suffix(path.suffix + ".tmp")
    save(temp)
    temp.replace(path)


def publish(folder, state):
    """Rebuild the CSV/best if interrupted after the atomic last checkpoint."""
    rows = state["history"]
    def write(path):
        with path.open("w", newline="", encoding="utf-8") as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    atomic(folder / "metrics.csv", write)
    if state["epoch"] == state["best_epoch"]:
        atomic(folder / "best.pt", lambda p: torch.save(state, p))


def stopping(rows):
    """Patience anchor need not equal the absolute best checkpoint."""
    anchor, stale = None, 0
    for row in rows:
        if row["epoch"] % RULE["interval"]:
            continue
        acc = row["val_acc"]
        if acc is None or not 0 <= acc <= 1:
            raise ValueError("Missing or invalid validation accuracy")
        if anchor is None or acc - anchor > RULE["min_delta_pp"] / 100 + 1e-12:
            anchor, stale = acc, 0
        else:
            stale += 1
    return anchor, stale


@torch.inference_mode()
def validate(net, pair):
    net.eval()
    x, y = pair
    loss = torch.zeros((), device=x.device)
    hits = torch.zeros((), dtype=torch.long, device=x.device)
    for bx, by in zip(x.split(256), y.split(256), strict=True):
        with inference_context(bx.device):
            logits = net(bx).float()
        loss += torch.nn.functional.cross_entropy(logits, by, reduction="sum")
        hits += (logits.argmax(1) == by).sum()
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite validation loss")
    return hits.item()/len(y), loss.item()/len(y)


def migrate(source, folder, cfg, net, validation):
    """Import a stopped course-only trajectory, never modify the source directory."""
    path = source / cfg["arm"] / "last.pt"
    saved = torch.load(path, weights_only=True, map_location="cpu")
    old = saved["config"]
    changes = {"epochs", "optimizer_steps", "schedule", "selection", "early_stopping",
               "decay_start_epoch", "prefix_phase"}
    if (cfg["model"] != "Shake26" or saved["epoch"] > cfg["decay_start_epoch"]
            or saved["epoch"] != len(saved["history"]) or old != read_json(path.parent / "config.json")
            or saved["split_sha256"] != sha256(folder / "split.json")
            or any(old.get(k) != cfg.get(k) for k in (old.keys() | cfg.keys()) - changes)):
        raise ValueError("Incompatible previous training run")
    from paired_shake_train import shake_lr
    rows = saved["history"]
    for i, row in enumerate(rows, 1):
        if row["epoch"] != i or not math.isclose(row["lr_end"], shake_lr(cfg, i*cfg["steps_per_epoch"])):
            raise ValueError("Previous LR curve or epoch mismatch")
        if i % RULE["interval"]:
            row["val_acc"] = None
        row.update(val_loss=None, val_tta_acc=None, eligible=False, best_epoch=0)
    # Old runs retained only best and last weights. Never invent a missing loss
    # or claim that an unavailable intermediate model can be returned.
    previous_best = saved["best_epoch"]
    selected, best = 0, -1.
    if saved["epoch"] % RULE["interval"] == 0:
        net.load_state_dict(saved["model"])
        acc, loss = validate(net, validation)
        if abs(acc - rows[-1]["val_acc"]) > .001:
            raise ValueError("Cannot reproduce validation on the imported weights")
        selected, best = saved["epoch"], rows[-1]["val_acc"]
        rows[-1].update(val_loss=loss, eligible=True, best_epoch=selected)
    anchor, stale = stopping(rows)
    saved.update(config=cfg, best_epoch=selected, best_score=best,
                 early_stop_anchor=anchor, stale_checks=stale,
                 scheduler=dict(step=saved["epoch"]*cfg["steps_per_epoch"], total=cfg["optimizer_steps"]))
    write_json(folder / "migration.json", dict(source=str(path), sha256=sha256(path),
               imported_epochs=len(rows), previous_best_epoch=previous_best,
               note="Only 5-epoch validation points count for patience; unavailable weights excluded from selection."))
    atomic(folder / "last.pt", lambda p: torch.save(saved, p))
    publish(folder, saved)


def fit(root, arm, until, resume, source=None):
    if until is not None and not 1 <= until <= MAX_EPOCHS:
        raise ValueError("Training is capped at 100 epochs")
    cfg = recipe(arm)
    if root.resolve() == Path("runs/paired_v1").resolve() or (source and source.resolve() == root.resolve()):
        raise ValueError("Old study is read-only; use a separate root")
    folder = root / arm
    last = folder / "last.pt"
    if (folder / "selection.json").exists():
        raise FileExistsError(f"Already locked: {folder}")
    if folder.exists() and not resume:
        raise FileExistsError(f"Use a fresh root or --resume: {folder}")
    if folder.exists() and not last.exists() and any((folder / f).exists() for f in ("best.pt", "metrics.csv")):
        raise FileNotFoundError(f"Missing {last}; refusing to replace existing results")
    device = torch.device("cuda")
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.benchmark_limit = 3
    torch.manual_seed(cfg["seed"])
    fast = arm in ("A","B")
    if fast:
        net, params = build_model(cfg["widths"], device)
    else:
        from shake26 import Shake26
        net = Shake26(cfg["widths"][0]).to(device=device, memory_format=torch.channels_last)
        params = sum(p.numel() for p in net.parameters())
    if params > 5_000_000:
        raise ValueError(f"Course limit exceeded: {params}")
    train, dev, unused, split = load_data(cache_path="outputs/accuracy_pixels.pt", split_seed=cfg["split_seed"])
    del unused
    if split != read_json(REFERENCE / "split.json"):
        raise ValueError("Course data or split differs from A0")
    mean, std = training_normalization(train[0])
    training, validation = (to_device(pair, device, mean, std) for pair in (train, dev))
    bs = cfg["batch_size"]
    steps = (math.ceil if fast else math.floor)(len(train[0]) / bs)
    del train, dev
    cfg.update(parameters=params, mean=mean, std=std, steps_per_epoch=steps,
               optimizer_steps=steps * cfg["epochs"], torch_version=str(torch.__version__),
               device=torch.cuda.get_device_name(), cuda=torch.version.cuda)
    if fast:
        old = read_json(REFERENCE / "config.json")
        for key in ("widths","batch_size","seed","split_seed","lr","cutout","parameters"):
            if old[key] != cfg[key]:
                raise ValueError(f"Mismatch with A0: {key}")
        initialize_whitening(net, training[0])
        opt, schedule = make_optimizer(net, bs, cfg["optimizer_steps"], cfg["lr"], cfg["weight_decay"])
        smooth = Lookahead(net)
        scaler = torch.amp.GradScaler("cuda")
    else:
        from paired_shake_train import ShakeTrainer
        trainer = ShakeTrainer(net, cfg)
        opt = trainer.optimizer
    if cfg["autoaugment"]:
        from paired_augment import autoaugment
    if folder.exists():
        if read_json(folder / "config.json") != cfg or read_json(folder / "split.json") != split:
            raise ValueError("Refusing resume with different data or configuration")
    else:
        folder.mkdir(parents=True)
        write_json(folder / "config.json", cfg)
        write_json(folder / "split.json", split)
    if not fast and source and not last.exists():
        migrate(source, folder, cfg, net, validation)
    rows, best, selected, elapsed = [], -1., 0, 0.
    if last.exists():
        saved = torch.load(last, weights_only=True, map_location="cpu")
        if cfg != saved["config"] or saved["split_sha256"] != sha256(folder / "split.json"):
            raise ValueError("Checkpoint mismatch")
        net.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        if fast:
            schedule.load_state_dict(saved["scheduler"])
            scaler.load_state_dict(saved["scaler"])
            for key, value in saved["lookahead"].items():
                smooth.average[key].copy_(value)
        torch.set_rng_state(saved["cpu_rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"])
        rows, best, selected = saved["history"], saved["best_score"], saved["best_epoch"]
        if len(rows) != saved["epoch"] or not 0 < len(rows) <= MAX_EPOCHS:
            raise ValueError("Invalid checkpoint epoch")
        if selected and selected != len(rows):
            prior = torch.load(folder / "best.pt", weights_only=True, map_location="cpu")
            if prior["epoch"] != selected or prior["config"] != cfg or prior["history"] != rows[:selected]:
                raise ValueError("Saved best not on the resumed trajectory")
            del prior
        elapsed = saved["seconds"]
        publish(folder, saved)
        del saved
    print(f"{folder}: {params:,} parameters, {len(rows)} completed", flush=True)
    stop = min(until or cfg["epochs"], cfg["epochs"])
    anchor, stale = stopping(rows)
    args = SimpleNamespace(**cfg, animal_loss=0.)
    for epoch in range(len(rows)+1, stop+1):
        if stale >= RULE["patience"]:
            break
        start = time.perf_counter()
        seeds = count(cfg["seed"] * 10_000_000 + (epoch-1)*steps)
        def policy(x):
            return autoaugment(x, next(seeds), mean, std)
        transform = policy if cfg["autoaugment"] else None
        if fast:
            loss, acc = train_epoch(net, training, opt, schedule, scaler, smooth, epoch, args,
                                    before_cutout=transform)
            lr = schedule.get_last_lr()[0]
        else:
            loss, acc, lr = trainer.epoch(training, epoch, transform)
        if not math.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss: {arm} epoch {epoch}")
        train_s = time.perf_counter() - start
        due = epoch % RULE["interval"] == 0
        val_acc, val_loss = validate(net, validation) if due else (None, None)
        if due and val_acc > best:
            best, selected = val_acc, epoch
        seconds = time.perf_counter() - start
        elapsed += seconds
        rows.append(dict(epoch=epoch, train_loss=loss, train_augmented_acc=acc, val_acc=val_acc,
                         val_loss=val_loss, eligible=due, val_tta_acc=None, lr_end=lr, train_seconds=train_s,
                         seconds=seconds, best_epoch=selected))
        anchor, stale = stopping(rows)
        state = dict(config=cfg, model=net.state_dict(), epoch=epoch, params=params, seconds=elapsed,
                     early_stop_anchor=anchor, stale_checks=stale,
                     history=rows, best_score=best, best_epoch=selected, optimizer=opt.state_dict(),
                     split_sha256=sha256(folder / "split.json"), cpu_rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state())
        if fast:
            state.update(lookahead=smooth.average, scheduler=schedule.state_dict(), scaler=scaler.state_dict())
        else:
            state.update(scheduler=dict(step=epoch*steps, total=cfg["optimizer_steps"]))
        atomic(last, lambda p: torch.save(state, p))
        publish(folder, state)
        if due:
            from paired_curves import render
            render(root)
        info = f"val={val_acc:.2%} val_loss={val_loss:.4f} stale={stale}/5" if due else ""
        print(f"{arm} {epoch}/{cfg['epochs']} CE={loss:.4f} train={acc:.2%} lr={lr:.6g} "
              f"{info} best={selected} {seconds:.2f}s", flush=True)
    if len(rows) == cfg["epochs"] or stale >= RULE["patience"]:
        lock = dict(epoch=selected, checkpoint_sha256=sha256(folder / "best.pt"),
                    completed_epochs=len(rows), stale_checks=stale,
                    stop_reason="early_stopping" if stale >= RULE["patience"] else "max_epochs",
                    config_sha256=sha256(folder / "config.json"), split_sha256=sha256(folder / "split.json"),
                    validation=rows[selected-1], seconds=elapsed)
        atomic(folder / "selection.json", lambda p: write_json(p, lock))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--until", type=int, help="Stop at this epoch without shortening the schedule")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--source", type=Path, help="Import the paused Shake runs from a separate root")
    args = parser.parse_args()
    fit(args.root, args.arm, args.until, args.resume, args.source)
