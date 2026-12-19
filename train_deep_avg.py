"""Exploratory four-stage ResNet: no test labels and no external training data."""

import argparse
import csv
import math
from pathlib import Path
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.transforms.functional import pil_to_tensor

from accuracy_data import load_data
from experiment import make_run_dir, write_json
from fast_cifar import augment_batch, evaluation_logits, Lookahead
from deep_avg_model import DeepAvgResNet
from predict import TestImages, read_template, validate_image_ids
from train_accuracy import build_model, evaluate, inference_context, normalize, read_json, save_weights, sha256


BASE_RUN = Path("runs/accuracy/20261219T024519Z_bec509ad")


@torch.inference_mode()
def freeze_target_like_group(dev, identifiers, device, base_config):
    """Rank untuned dev images by out-of-fold resemblance to unlabeled competition images."""
    _, template = read_template("sample_submission.csv")
    tournament = TestImages("test_images", transform=pil_to_tensor)
    validate_image_ids(tournament, template)
    tournament_pixels = torch.cat(list(DataLoader(tournament, batch_size=256)), dim=0)
    combined = torch.cat((dev[0], tournament_pixels), dim=0)
    base, _ = build_model(base_config["widths"], device)
    weight_path = BASE_RUN / "best.pt"
    if sha256(weight_path) != read_json(BASE_RUN / "selection.json")["checkpoint_sha256"]:
        raise ValueError("Reference weights changed")
    base.load_state_dict(torch.load(weight_path, map_location="cpu", weights_only=True)["model"])
    base.eval()
    features, guesses = [], []
    with inference_context(device):
        for batch in combined.split(256):
            pixels = normalize(batch, device, base_config["mean"], base_config["std"])
            layer = base.stages(torch.nn.functional.gelu(base.whitening(pixels)))
            features.append(layer.float().mean((2, 3)).cpu().numpy())
            logits = evaluation_logits(base, pixels, tta=base_config["tta"])
            guesses.append(logits.argmax(1).cpu().numpy())
    guesses = np.concatenate(guesses)
    labels = np.r_[np.zeros(len(dev[1]), dtype=int), np.ones(len(tournament), dtype=int)]
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=2026).split(labels, 10 * labels + guesses))
    estimator = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000))
    with threadpool_limits(limits=2):
        oof = cross_val_predict(estimator, np.concatenate(features), labels, cv=folds, method="predict_proba")[:, 1]
    group = np.argsort(oof[:len(dev[1])])[-len(dev[1]) // 4:]
    group_ids = [identifiers[i] for i in group]
    reference = {
        "clean": float((guesses[:len(dev[1])] == dev[1].numpy()).mean()),
        "target_like": float((guesses[group] == dev[1].numpy()[group]).mean()),
    }
    return torch.as_tensor(group, device=device), group_ids, reference


def training_score(model, dev, target_like, tta):
    images, labels = dev
    return {
        "clean": evaluate(model, dev, tta),
        "target_like": evaluate(model, (images[target_like], labels[target_like]), tta),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1:
        parser.error("epochs and batch size must be positive")
    torch.manual_seed(2026)
    torch.set_num_threads(6)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = device.type == "cuda"
    torch.backends.cudnn.benchmark_limit = 3
    base_config = read_json(BASE_RUN / "config.json")
    train, dev, unused, split = load_data(
        base_config["images"], base_config["labels"],
        split_seed=base_config["split_seed"], cache_path=base_config["cache"],
    )
    del unused
    if split != read_json(BASE_RUN / "split.json"):
        raise ValueError("Dataset no longer matches the reference split")
    group, group_ids, reference = freeze_target_like_group(dev, split["val_ids"], device, base_config)
    print("Locked the 625-image target-like dev group:", reference, flush=True)
    torch.manual_seed(2026)
    train_x = normalize(train[0], device, base_config["mean"], base_config["std"])
    train_y = train[1].to(device)
    validation = normalize(dev[0], device, base_config["mean"], base_config["std"]), dev[1].to(device)
    del train, dev
    model = DeepAvgResNet().to(device=device, memory_format=torch.channels_last)
    params = sum(parameter.numel() for parameter in model.parameters())
    if params > 5_000_000:
        raise ValueError(f"Parameter cap violated: {params}")
    run = make_run_dir(Path("outputs/private_research"))
    config = {
        "model_name": "DeepAvgResNet", "mean": base_config["mean"], "std": base_config["std"],
        "labels": base_config["labels"],
        "parameters": params, "base_run": str(BASE_RUN), "epochs": args.epochs, "batch_size": args.batch_size,
        "seed": 2026, "peak_lr": 0.20, "cutout": 8, "label_smoothing": 0.1, "tta": base_config["tta"],
        "weight_decay": 0.0005, "augmentation": "reflect translation, horizontal flip and cutout",
        "reference": reference, "target_like_dev_ids": group_ids, "split_sha256": sha256(BASE_RUN / "split.json"),
    }
    write_json(run / "config.json", config)
    print(f"{run} | {params:,} parameters | {device}", flush=True)

    optimizer = torch.optim.SGD(
        model.parameters(), lr=config["peak_lr"], momentum=0.9, nesterov=True,
        weight_decay=config["weight_decay"], fused=device.type == "cuda",
    )
    total_steps = args.epochs * math.ceil(len(train_x) / args.batch_size)
    warmup = max(1, total_steps // 12)

    def schedule(step):
        if step < warmup:
            return 0.15 + 0.85 * step / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.01 + 0.99 * (1 + math.cos(math.pi * progress)) / 2

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    smoother = Lookahead(model)
    criterion = nn.CrossEntropyLoss(label_smoothing=config["label_smoothing"])
    best, best_acc = None, -1.0

    with (run / "metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("epoch", "train_aug_acc", "clean_val_acc", "target_like_val_acc", "seconds"))
        step = 0
        for epoch in range(1, args.epochs + 1):
            started = time.perf_counter()
            model.train()
            hits = torch.zeros((), dtype=torch.long, device=device)
            for index in torch.randperm(len(train_x), device=device).split(args.batch_size):
                inputs = augment_batch(train_x[index], cutout=config["cutout"]).contiguous(memory_format=torch.channels_last)
                labels = train_y[index]
                optimizer.zero_grad(set_to_none=True)
                with inference_context(device):
                    logits = model(inputs)
                    loss = criterion(logits, labels)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                hits += (logits.detach().argmax(1) == labels).sum()
                step += 1
                if step % 5 == 0:
                    smoother.step(model, step / total_steps)
            augmented_acc = hits.item() / len(train_x)
            clean = hard = None
            if epoch % 5 == 0 or epoch > args.epochs - 10:
                scores = training_score(model, validation, group, config["tta"])
                clean, hard = scores["clean"]["accuracy"], scores["target_like"]["accuracy"]
                ranking = 0.4 * clean + 0.6 * hard
                if ranking > best_acc:
                    best_acc = ranking
                    save_weights(run / "best_deep_avg.pt", model, epoch)
                    best = {"epoch": epoch, **scores}
            elapsed = time.perf_counter() - started
            writer.writerow((epoch, augmented_acc, clean, hard, round(elapsed, 2)))
            handle.flush()
            print(f"Epoch {epoch:02d}/{args.epochs} | train augmented {augmented_acc:.2%} | clean {clean} | "
                  f"target-like {hard} | {elapsed:.1f}s", flush=True)

    write_json(run / "summary.json", {"best": best, "reference": reference, "parameters": params,
                                      "competition_labels_used": False, "local_final_test_scored": False,
                                      "checkpoint_sha256": sha256(run / "best_deep_avg.pt")})
    print(run / "summary.json", flush=True)


if __name__ == "__main__":
    main()
