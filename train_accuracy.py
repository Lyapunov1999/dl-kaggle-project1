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

from accuracy_data import load_data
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


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="fit and select using train and validation only")
    train.add_argument("--images", type=Path, default=Path("train_images"))
    train.add_argument("--labels", type=Path, default=Path("train_labels.csv"))
    train.add_argument("--cache", type=Path, default=Path("outputs/accuracy_pixels.pt"))
    train.add_argument("--runs-dir", type=Path, default=Path("runs/accuracy"))
    train.add_argument("--split-seed", type=int, default=42)
    train.add_argument("--seed", type=int, default=2026)
    train.add_argument("--epochs", type=int, default=50)
    train.add_argument("--batch-size", type=int, default=512)
    train.add_argument("--lr", type=float, default=9.0)
    train.add_argument("--cutout", type=int, default=12)
    train.add_argument("--widths", type=int, nargs=3, default=DEFAULT_WIDTHS)
    final = commands.add_parser("evaluate-test", help="score a locked checkpoint on the final holdout")
    final.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "train" and (
        min(args.epochs, args.batch_size, *args.widths) < 1
        or min(args.split_seed, args.seed) < 0
        or not (math.isfinite(args.lr) and args.lr > 0)
        or not 0 <= args.cutout <= 32
    ):
        parser.error("Invalid epochs, batch size, widths, seeds, learning rate or cutout size")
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


def build_model(widths, device):
    model = FastCifarResNet(widths=widths).to(device=device, memory_format=torch.channels_last)
    params = sum(p.numel() for p in model.parameters())
    if params > 5_000_000:
        raise ValueError(f"Model exceeds the 5,000,000-parameter limit: {params:,}")
    return model, params


def save_weights(path, model, epoch):
    temp = path.with_suffix(".tmp")
    try:
        torch.save({"model": model.state_dict(), "epoch": epoch}, temp)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def train_epoch(model, pair, optimizer, scheduler, scaler, lookahead, epoch, args):
    images, targets = pair
    model.train()
    model.whitening.bias.requires_grad_(epoch <= 3)
    total_loss = torch.zeros((), device=images.device)
    total_correct = torch.zeros((), dtype=torch.long, device=images.device)
    indices = torch.randperm(len(images), device=images.device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.2)
    steps = math.ceil(len(images) / args.batch_size)
    for batch_index, index in enumerate(indices.split(args.batch_size), 1):
        labels = targets[index]
        batch = augment_batch(images[index], cutout=args.cutout)
        optimizer.zero_grad(set_to_none=True)
        with inference_context(images.device):
            logits = model(batch.contiguous(memory_format=torch.channels_last))
            loss = criterion(logits, labels)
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


def train(args, device):
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(8, torch.get_num_threads()))
    torch.backends.cudnn.benchmark = device.type == "cuda"
    torch.backends.cudnn.benchmark_limit = 3
    train_cpu, validation_cpu, unused_test, split = load_data(
        args.images, args.labels, split_seed=args.split_seed, cache_path=args.cache
    )
    del unused_test
    mean, std = training_normalization(train_cpu[0])
    training = to_device(train_cpu, device, mean, std)
    validation = to_device(validation_cpu, device, mean, std)
    del train_cpu, validation_cpu
    model, params = build_model(args.widths, device)
    initialize_whitening(model, training[0])
    total_steps = args.epochs * math.ceil(len(training[0]) / args.batch_size)
    optimizer, scheduler = make_optimizer(model, args.batch_size, total_steps, lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    lookahead = Lookahead(model)

    run = make_run_dir(args.runs_dir)
    print(f"Run: {run} | device={device} | parameters={params:,}", flush=True)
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
    write_json(run / "config.json", config)
    write_json(run / "split.json", split)

    best = (-1, -1)
    selected_epoch = None
    checkpoint = run / "best.pt"
    with (run / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("epoch", "train_augmented_acc", "train_loss", "val_acc", "val_tta_acc", "seconds"))
        for epoch in range(1, args.epochs + 1):
            started = time.perf_counter()
            train_loss, augmented_acc = train_epoch(model, training, optimizer, scheduler, scaler, lookahead, epoch, args)
            clean = evaluate(model, validation, 0)
            # Full six-view scoring is needed for selection near the target, not while the model is still warming up.
            tta = evaluate(model, validation, TTA) if clean["accuracy"] >= 0.90 or epoch == args.epochs else None
            score = (tta["correct"], clean["correct"]) if tta else (-1, clean["correct"])
            if score > best:
                best, selected_epoch = score, epoch
                save_weights(checkpoint, model, epoch)
            seconds = time.perf_counter() - started
            tta_acc = tta["accuracy"] if tta else None
            writer.writerow((epoch, augmented_acc, train_loss, clean["accuracy"], tta_acc, round(seconds, 2)))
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


def evaluate_test(run, device):
    config = read_json(run / "config.json")
    selection = read_json(run / "selection.json")
    checkpoint = run / "best.pt"
    if sha256(checkpoint) != selection["checkpoint_sha256"]:
        raise ValueError("Locked checkpoint hash mismatch")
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
    model, _ = build_model(config["widths"], device)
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
    if args.command == "train":
        train(args, device)
    else:
        evaluate_test(args.run, device)


if __name__ == "__main__":
    main()
