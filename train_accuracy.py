"""Train from scratch with a locked local holdout for the three-way accuracy goal."""

import argparse
import csv
import hashlib
import json
import math
import os
import time
from contextlib import nullcontext
from pathlib import Path

import torch
from torch import nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from accuracy_data import load_data
from benchmark_model import DEFAULT_BLOCKS as BENCHMARK_BLOCKS
from benchmark_model import DEFAULT_WIDTHS as BENCHMARK_WIDTHS
from benchmark_model import MultiScaleCifarResNet
from benchmark_recipe import augment_view, consistency_loss
from data import CLASS_NAMES
from experiment import make_run_dir, write_json
from fast_cifar import (
    FastCifarResNet,
    Lookahead,
    augment_batch,
    evaluation_logits,
    initialize_whitening,
    make_optimizer,
)


TARGET = 0.95
TTA = 2
EVAL_BATCH_SIZE = 256
DEFAULT_WIDTHS = (64, 256, 384)
EMA_DECAY = 0.95
EMA_INTERVAL = 5


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="fit and select using train and validation only")
    benchmark = commands.add_parser("benchmark", help="train the multi-scale CNN and consistency recipe")
    for command in (train, benchmark):
        command.add_argument("--images", type=Path, default=Path("train_images"))
        command.add_argument("--labels", type=Path, default=Path("train_labels.csv"))
        command.add_argument("--cache", type=Path, default=Path("outputs/accuracy_pixels.pt"))
        command.add_argument("--split-seed", type=int, default=42)
        command.add_argument("--seed", type=int, default=2026)
        command.add_argument("--widths", type=int, nargs=3)
    train.add_argument("--runs-dir", type=Path, default=Path("runs/accuracy"))
    train.add_argument("--epochs", type=int, default=50)
    train.add_argument("--batch-size", type=int, default=512)
    train.add_argument("--lr", type=float, default=9.0)
    train.add_argument("--cutout", type=int, default=12)
    train.add_argument("--pooling", choices=("floor", "ceil"), default="floor",
                       help="Keep the original floor pooling or retain partial first-stage windows")
    train.add_argument("--animal-loss", type=float, default=0.0,
                       help="Extra within-animal classification weight (default: disabled)")
    train.add_argument("--alternate-flip", action="store_true",
                       help="Randomize each image's initial orientation, then reverse it every epoch")
    train.set_defaults(widths=DEFAULT_WIDTHS)
    benchmark.set_defaults(widths=BENCHMARK_WIDTHS)
    benchmark.add_argument("--runs-dir", type=Path, default=Path("runs/benchmark"))
    benchmark.add_argument("--epochs", type=int, default=65)
    benchmark.add_argument("--batch-size", type=int, default=384)
    benchmark.add_argument("--lr", type=float, default=0.15, help="peak SGD learning rate")
    benchmark.add_argument("--cutout", type=int, default=8)
    benchmark.add_argument("--blocks", type=int, nargs=3, default=BENCHMARK_BLOCKS)
    benchmark.add_argument("--weight-decay", type=float, default=0.0005)
    benchmark.add_argument("--label-smoothing", type=float, default=0.05)
    benchmark.add_argument("--consistency-weight", type=float, default=8.0, help="JSD weight; 0 disables it")
    benchmark.add_argument("--consistency-fraction", type=float, default=0.25)
    benchmark.add_argument("--severity", type=float, default=0.5)
    final = commands.add_parser("evaluate-test", help="score a locked checkpoint on the final holdout")
    final.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    if args.command != "evaluate-test" and (
        min(args.epochs, args.batch_size, *args.widths) < 1
        or min(args.split_seed, args.seed) < 0
        or not (math.isfinite(args.lr) and args.lr > 0)
        or not 0 <= args.cutout <= 32
    ):
        parser.error("Invalid epochs, batch size, widths, seeds, learning rate or cutout size")
    if args.command == "train" and not (math.isfinite(args.animal_loss) and args.animal_loss >= 0):
        parser.error("animal-loss must be finite and nonnegative")
    if args.command == "benchmark" and (
        min(args.blocks) < 1
        or not (math.isfinite(args.weight_decay) and args.weight_decay >= 0)
        or not (math.isfinite(args.consistency_weight) and args.consistency_weight >= 0)
        or not 0 <= args.label_smoothing < 1
        or not 0 < args.consistency_fraction <= 1
        or not 0 < args.severity <= 1
    ):
        parser.error("Invalid benchmark depth, decay, smoothing or consistency settings")
    return args


def inference_context(device):
    return torch.autocast("cuda", dtype=torch.float16) if device.type == "cuda" else nullcontext()


def normalize(images, device, mean, std):
    pixels = images.to(device, dtype=torch.float32, memory_format=torch.channels_last).div_(255)
    pixels.sub_(torch.tensor(mean, device=device).view(1, 3, 1, 1))
    pixels.div_(torch.tensor(std, device=device).view(1, 3, 1, 1))
    return pixels.half() if device.type == "cuda" else pixels


def training_normalization(images):
    # Calculate in chunks and use only the fitting subset.
    sums = torch.zeros(3, dtype=torch.float64)
    squares = torch.zeros_like(sums)
    for batch in images.split(2048):
        pixels = batch.float().div_(255)
        sums += pixels.sum((0, 2, 3), dtype=torch.float64)
        squares += pixels.square().sum((0, 2, 3), dtype=torch.float64)
    pixels_per_channel = len(images) * images.shape[2] * images.shape[3]
    mean = sums / pixels_per_channel
    return mean.tolist(), (squares / pixels_per_channel - mean.square()).sqrt().tolist()


def to_device(pair, device, mean, std):
    images, targets = pair
    return normalize(images, device, mean, std), targets.to(device)


@torch.inference_mode()
def evaluate(model, pair, tta):
    model.eval()
    images, targets = pair
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    with inference_context(images.device):
        for batch, labels in zip(images.split(EVAL_BATCH_SIZE), targets.split(EVAL_BATCH_SIZE), strict=True):
            logits = evaluation_logits(model, batch, tta=tta)
            correct += (logits.argmax(1) == labels).sum()
    count = correct.item()
    return {"correct": count, "total": len(targets), "accuracy": count / len(targets)}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_model(widths, device, *, blocks=None, pooling="floor"):
    model = (FastCifarResNet(widths=widths, pooling=pooling) if blocks is None else
             MultiScaleCifarResNet(widths=widths, blocks=blocks))
    params = sum(p.numel() for p in model.parameters())
    if params > 5_000_000:
        raise ValueError(f"Model exceeds the 5,000,000-parameter limit: {params:,}")
    return model.to(device=device, memory_format=torch.channels_last), params


def save_weights(path, model, epoch, *, config=None, val_acc=None):
    temp = path.with_suffix(".tmp")
    checkpoint = {"model": model.state_dict(), "epoch": epoch}
    if config is not None:
        checkpoint.update(config=config, val_acc=val_acc)
    try:
        torch.save(checkpoint, temp)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def animal_loss(logits, targets):
    """Contrast the six animal classes using the original logits, without a second head."""
    # CIFAR order: bird, cat, deer, dog, frog and horse occupy columns 2 through 7.
    # A masked batch mean keeps the loss finite even for an all-vehicle batch.
    animals = (targets >= 2) & (targets <= 7)
    within_group = nn.functional.cross_entropy(
        logits[:, 2:8].float(), (targets - 2).masked_fill(~animals, -100),
        label_smoothing=0.1, reduction="none",
    )
    return within_group.mean()


def train_epoch(model, pair, optimizer, scheduler, scaler, lookahead, epoch, args, *,
                initial_flips=None, before_cutout=None):
    images, targets = pair
    model.train()
    model.whitening.bias.requires_grad_(epoch <= 3)
    total_loss = torch.zeros((), device=images.device)
    total_correct = torch.zeros((), dtype=torch.long, device=images.device)
    indices = torch.randperm(len(images), device=images.device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.2)
    steps = math.ceil(len(images) / args.batch_size)
    # The orientation belongs to the training sample, not its shuffled batch position.
    flips = initial_flips
    if flips is not None and epoch % 2 == 0:
        flips = ~flips
    for batch_index, index in enumerate(indices.split(args.batch_size), 1):
        labels = targets[index]
        batch = augment_batch(images[index], cutout=args.cutout, before_cutout=before_cutout,
                              flip_mask=None if flips is None else flips[index])
        optimizer.zero_grad(set_to_none=True)
        with inference_context(images.device):
            logits = model(batch.contiguous(memory_format=torch.channels_last))
            loss = criterion(logits, labels)
            if args.animal_loss:
                loss = loss + args.animal_loss * animal_loss(logits, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        step = (epoch - 1) * steps + batch_index
        if step % 5 == 0:
            lookahead.step(model, step / (steps * args.epochs))
        total_loss += loss.detach() * len(labels)
        total_correct += (logits.detach().argmax(1) == labels).sum()
    return total_loss.item() / len(images), total_correct.item() / len(images)


def benchmark_optimizer(model, args, total_steps):
    weights, biases_and_norms = [], []
    for parameter in model.parameters():
        if parameter.requires_grad:
            (weights if parameter.ndim > 1 else biases_and_norms).append(parameter)
    optimizer = torch.optim.SGD(
        [{"params": weights, "weight_decay": args.weight_decay}, {"params": biases_and_norms}],
        lr=args.lr, momentum=0.9, nesterov=True, fused=next(model.parameters()).is_cuda,
    )
    warmup = max(1, min(5 * math.ceil(total_steps / args.epochs), total_steps // 10))

    def multiplier(step):
        if step < warmup:
            return 0.2 + 0.8 * step / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.01 + 0.99 * (1 + math.cos(math.pi * progress)) / 2

    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def benchmark_epoch(model, pair, optimizer, scheduler, scaler, ema, epoch, args):
    images, targets = pair
    model.train()
    device = images.device
    sums = torch.zeros(4, device=device)
    indices = torch.randperm(len(images), device=device)
    steps = math.ceil(len(images) / args.batch_size)
    for batch_number, index in enumerate(indices.split(args.batch_size), start=1):
        labels = targets[index]
        anchor = augment_batch(images[index], cutout=args.cutout)
        inputs = anchor
        if args.consistency_weight:
            # The first rows are a random subset because the whole epoch is shuffled.
            count = max(1, math.ceil(len(index) * args.consistency_fraction))
            subset = anchor[:count]
            inputs = torch.cat((anchor, augment_view(subset, args.severity),
                                augment_view(subset, args.severity)))
        optimizer.zero_grad(set_to_none=True)
        with inference_context(device):
            logits = model(inputs.contiguous(memory_format=torch.channels_last))
        anchor_logits = logits[:len(index)].float()
        supervised = nn.functional.cross_entropy(anchor_logits, labels, label_smoothing=args.label_smoothing)
        consistency = supervised.new_zeros(())
        if args.consistency_weight:
            first, second = logits[len(index):].chunk(2)
            consistency = consistency_loss(anchor_logits[:count], first, second)
        loss = supervised + args.consistency_weight * consistency
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        step = (epoch - 1) * steps + batch_number
        if step % EMA_INTERVAL == 0 or batch_number == steps:
            ema.update_parameters(model)
        sums[0] += loss.detach() * len(labels)
        sums[1] += (anchor_logits.detach().argmax(1) == labels).sum()
        sums[2] += supervised.detach() * len(labels)
        sums[3] += consistency.detach() * len(labels)
    return (sums / len(images)).tolist()


def train(args, device):
    benchmark = args.command == "benchmark"
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(8, torch.get_num_threads()))
    torch.backends.cudnn.benchmark = device.type == "cuda"
    torch.backends.cudnn.benchmark_limit = 3
    model, params = build_model(args.widths, device, blocks=args.blocks if benchmark else None,
                                pooling="floor" if benchmark else args.pooling)
    train_cpu, validation_cpu, unused_test, split = load_data(
        args.images, args.labels, split_seed=args.split_seed, cache_path=args.cache
    )
    del unused_test
    mean, std = training_normalization(train_cpu[0])
    training = to_device(train_cpu, device, mean, std)
    validation = to_device(validation_cpu, device, mean, std)
    del train_cpu, validation_cpu
    whiten_images = training[0]
    if benchmark:
        # Sample across the training split rather than preferentially using low CSV IDs.
        indices = torch.randperm(len(whiten_images), device=device)[:4096]
        whiten_images = whiten_images[indices]
    initialize_whitening(model, whiten_images)
    del whiten_images
    total_steps = args.epochs * math.ceil(len(training[0]) / args.batch_size)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    ema = None
    initial_flips = None
    if benchmark:
        optimizer, scheduler = benchmark_optimizer(model, args, total_steps)
        ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(EMA_DECAY))
    else:
        optimizer, scheduler = make_optimizer(model, args.batch_size, total_steps, lr=args.lr)
        lookahead = Lookahead(model)
        if args.alternate_flip:
            generator = torch.Generator(device=device).manual_seed(args.seed + 1)
            initial_flips = torch.rand(len(training[0]), generator=generator, device=device) < 0.5

    run = make_run_dir(args.runs_dir)
    print(f"Run: {run} | {type(model).__name__} | device={device} | parameters={params:,}", flush=True)
    config = {
        "images": str(args.images.resolve()),
        "labels": str(args.labels.resolve()),
        "cache": str(args.cache.resolve()),
        "split_seed": args.split_seed,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "optimizer_steps": total_steps,
        "lr": args.lr,
        "cutout": args.cutout,
        "widths": args.widths,
        "parameters": params,
        "mean": mean,
        "std": std,
        "tta": TTA,
        "torch_version": str(torch.__version__),
    }
    if benchmark:
        config.update(
            recipe="multiscale-jsd-v1", blocks=args.blocks,
            model={"name": type(model).__name__, "widths": list(args.widths),
                   "blocks": list(args.blocks), "parameters": params},
            data={"mean": mean, "std": std, "class_names": list(CLASS_NAMES)},
            optimizer="Nesterov SGD", momentum=0.9, weight_decay=args.weight_decay,
            schedule="linear warmup then cosine decay to 1% of peak LR",
            ema_decay=EMA_DECAY, ema_interval=EMA_INTERVAL,
            label_smoothing=args.label_smoothing, consistency_weight=args.consistency_weight,
            consistency_fraction=args.consistency_fraction, severity=args.severity,
        )
    else:
        config.update(recipe="airbench", pooling=args.pooling, animal_loss=args.animal_loss,
                      alternate_flip=args.alternate_flip)
    write_json(run / "config.json", config)
    write_json(run / "split.json", split)

    best = (-1, -1)
    selected_epoch = None
    checkpoint = run / "best.pt"
    with (run / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        extra = ("train_ce", "train_jsd", "lr") if benchmark else ()
        writer.writerow(("epoch", "train_augmented_acc", "train_loss", "val_acc", "val_tta_acc", "seconds", *extra))
        for epoch in range(1, args.epochs + 1):
            started = time.perf_counter()
            if ema is not None:
                lr = scheduler.get_last_lr()[0]
                train_loss, augmented_acc, ce, jsd = benchmark_epoch(
                    model, training, optimizer, scheduler, scaler, ema, epoch, args
                )
                resolved_model = ema.module
                extra = (ce, jsd, lr)
            else:
                train_loss, augmented_acc = train_epoch(
                    model, training, optimizer, scheduler, scaler, lookahead, epoch, args,
                    initial_flips=initial_flips,
                )
                resolved_model = model
            clean = evaluate(resolved_model, validation, 0)
            # Full six-view scoring is needed for selection near the target, not while the model is still warming up.
            tta = evaluate(resolved_model, validation, TTA) if clean["accuracy"] >= 0.90 or epoch == args.epochs else None
            score = (tta["correct"], clean["correct"]) if tta else (-1, clean["correct"])
            if score > best:
                best, selected_epoch = score, epoch
                save_weights(checkpoint, resolved_model, epoch, config=config if benchmark else None,
                             val_acc=(tta or clean)["accuracy"])
            seconds = time.perf_counter() - started
            tta_acc = tta["accuracy"] if tta else None
            writer.writerow((epoch, augmented_acc, train_loss, clean["accuracy"], tta_acc, round(seconds, 2), *extra))
            file.flush()
            print(
                f"Epoch {epoch:02d}/{args.epochs} | train augmented {augmented_acc:.2%} | "
                f"val {clean['accuracy']:.2%} | val TTA {f'{tta_acc:.2%}' if tta else '-'} | {seconds:.1f}s",
                flush=True,
            )

    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model"])
    selection = {
        "epoch": selected_epoch,
        "checkpoint_sha256": sha256(checkpoint),
        "config_sha256": sha256(run / "config.json"),
        "train": evaluate(model, training, TTA),
        "train_single_view": evaluate(model, training, 0),
        "validation": evaluate(model, validation, TTA),
        "validation_single_view": evaluate(model, validation, 0),
    }
    write_json(run / "selection.json", selection)
    print(json.dumps(selection, indent=2), flush=True)
    print(f"Selection locked: {run}. Final holdout not scored.", flush=True)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_selection(run):
    """Check the graph settings as well as the weights: pooling has no state_dict entry."""
    selection = read_json(run / "selection.json")
    if sha256(run / "best.pt") != selection["checkpoint_sha256"]:
        raise ValueError("Locked checkpoint hash mismatch")
    if "config_sha256" in selection and sha256(run / "config.json") != selection["config_sha256"]:
        raise ValueError("Locked config hash mismatch")
    return selection


def evaluate_test(run, device):
    selection = read_selection(run)
    config = read_json(run / "config.json")
    checkpoint = run / "best.pt"
    if any(selection[name]["accuracy"] <= TARGET for name in ("train", "validation")):
        raise ValueError("Train and validation must both exceed 95%; final holdout was not scored")
    split_path = run / "split.json"
    split_digest = sha256(split_path)
    result_path = run / "holdout_result.json"
    if result_path.exists():
        result = read_json(result_path)
        if (result["checkpoint_sha256"] != selection["checkpoint_sha256"]
                or result["split_sha256"] != split_digest):
            raise ValueError("Existing holdout result belongs to a different checkpoint or split")
        print(json.dumps(result, indent=2))
        return
    unused_train, unused_val, test_cpu, split = load_data(
        config["images"], config["labels"], split_seed=config["split_seed"], cache_path=config["cache"]
    )
    del unused_train, unused_val
    if split != read_json(split_path):
        raise ValueError("Current dataset/split differs from the locked run")
    test = to_device(test_cpu, device, config["mean"], config["std"])
    model, _ = build_model(config["widths"], device, blocks=config.get("blocks"),
                           pooling=config.get("pooling", "floor"))
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model"])
    result = {
        **selection,
        "split_sha256": split_digest,
        "test": evaluate(model, test, config["tta"]),
        "test_single_view": evaluate(model, test, 0),
        "target": TARGET,
    }
    result["meets_target"] = all(result[name]["accuracy"] > TARGET for name in ("train", "validation", "test"))
    write_json(result_path, result)
    print(json.dumps(result, indent=2))


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.command == "evaluate-test":
        evaluate_test(args.run, device)
    else:
        train(args, device)


if __name__ == "__main__":
    main()
