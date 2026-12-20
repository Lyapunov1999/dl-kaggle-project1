"""Airbench 96-small with convolution-only Muon, no change to inference.

Optimizer reference: Keller Jordan, cifar10-airbench/airbench94_muon.py
https://github.com/KellerJordan/cifar10-airbench/tree/4c1b6d1e3889b037efadcfd5c0ea65b246592362

Upstream optimizer license:
Copyright (c) 2024 Keller Jordan

Permission is hereby granted, free of charge, to any person obtaining
a copy of this software and associated documentation files (the
"Software"), to deal in the Software without restriction, including
without limitation the rights to use, copy, modify, merge, publish,
distribute, sublicense, and/or sell copies of the Software, and to
permit persons to whom the Software is furnished to do so, subject to
the following conditions:

The above copyright notice and this permission notice shall be
included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE
LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION
WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""

import argparse
import csv
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from experiment import make_run_dir, write_json
from frozen_hard import metric
from mine_recent import RECENT, read_source
from refine_hard import cohorts, score_training, selection_key
from score_airbench import predict_logits
from train_accuracy import read_json, sha256, training_normalization
from train_hard import balance_weights


def whiten_update(tensor):
    """Three quintic Newton-Schulz iterations on the flattened convolution."""
    matrix = tensor.flatten(1)
    tall = matrix.shape[0] > matrix.shape[1]
    a = matrix.T if tall else matrix
    a = a / a.norm().clamp_min(1e-7)
    if a.is_cuda:
        a = a.bfloat16()
    for _ in range(3):
        gram = a @ a.T
        a = 3.4445 * a + (2.0315 * (gram @ gram) - 4.775 * gram) @ a
    return (a.T if tall else a).reshape(tensor.shape).to(tensor.dtype)


@torch.no_grad()
def muon_step(filters, velocities, rate):
    for param, velocity in zip(filters, velocities, strict=True):
        velocity.mul_(.6).add_(param.grad)
        direction = whiten_update(param.grad.add(velocity, alpha=.6))
        param.mul_(math.sqrt(len(param)) / param.norm().clamp_min(1e-7))
        param.add_(direction, alpha=-rate)


def split_parameters(model):
    conv = [p for p in model.parameters() if p.requires_grad and p.ndim == 4]
    biases = [m.bias for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    groups = [([model[0].bias], .053), (biases, .053), ([model[-2].weight], .67 * (9 / 256) ** 2)]
    params = conv + [p for group, _ in groups for p in group]
    expected = {p for p in model.parameters() if p.requires_grad}
    if len(params) != len(expected) or set(params) != expected or len(conv) != 9:
        raise ValueError("Unexpected trainable parameters")
    return conv, groups


def train(args):
    from train_airbench import CourseLoader, RECIPES, SMALL_WIDTHS, build_net, normalized, utils

    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark_limit = 3
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 CUDA needed for the convolution updates")
    run = make_run_dir(args.run / "muon")
    print("Run:", run, flush=True)
    (x, y), (vx, vy), split, _ = read_source()
    write_json(run / "split.json", split)
    digest = sha256(run / "split.json")
    path = args.run / "fit_diagnosis.csv"
    info = read_json(args.run / "baseline.json")
    parent = RECENT["control"]
    if digest != info["split_sha256"] or sha256(parent / "split.json") != digest or sha256(path) != info["diagnosis_sha256"]:
        raise ValueError("Changed weights or split")
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    ids = split["train_ids"]
    if [int(r["id"]) for r in rows] != ids or [int(r["true_label"]) for r in rows] != y.tolist():
        raise ValueError("Weight mapping changed")
    lookup = {k: i for i, k in enumerate(ids)}
    extra = read_json(parent / "sampling.json")["additional_ids"]
    draw = torch.tensor([*range(len(y)), *(lookup[k] for k in extra)])
    if y[draw].bincount().tolist() != [5120] * 10:
        raise ValueError("Expected a balanced 51,200-image draw")
    weights = balance_weights(torch.tensor([float(r["weight"]) for r in rows]), y, draw)
    groups = cohorts(rows)
    review = torch.stack(list(groups.values())).any(0)
    mean, std = training_normalization(x)
    batch = 1024
    augment = RECIPES["96-small"].hyp["aug"]
    torch.manual_seed(args.seed)
    loader = CourseLoader((x[draw], draw), mean, std, batch, augment)
    pixels = normalized(x, mean, std)
    labels, weights = y.cuda(), weights.cuda()
    model = build_net("96-small").float()
    utils.init_whitening_conv(model[0], pixels[:5000])
    filters, sgd_groups = split_parameters(model)
    buffers = [torch.zeros_like(p) for p in filters]
    # Reference SGD uses SUM reduction and a /256 classifier. We use mean
    # reduction and /9. Adjust head rate quadratically to preserve logit steps.
    optimizer = torch.optim.SGD([dict(params=ps, lr=lr*batch, peak=lr*batch, weight_decay=2e-6/lr)
                                 for ps, lr in sgd_groups], momentum=.85, nesterov=True, fused=True)
    count = sum(p.numel() for p in model.parameters())
    if count != 4_846_648:
        raise ValueError("Unexpected model size")
    cfg = dict(variant="96-small", widths=SMALL_WIDTHS, parameters=count, seed=args.seed,
               mean=mean, std=std, aug=augment, tta=2, altflip=True, split_sha256=digest,
               steps=args.epochs*len(loader), epochs=args.epochs, batch=batch, label_smoothing=.2,
               conv_optimizer="Muon", muon_lr=args.rate, muon_momentum=.6, ns_steps=3,
               sgd_peaks=[g["peak"] for g in optimizer.param_groups], sgd_momentum=.85,
               training_weights=sha256(path), draw_sha256=sha256(parent / "sampling.json"),
               training_dtype="bf16 autocast / fp32 master", torch_version=str(torch.__version__),
               device=torch.cuda.get_device_name())
    folder = run / "96-small"
    folder.mkdir()
    write_json(folder / "config.json", cfg)
    evaluator = build_net("96-small")
    best, step, curve = None, 0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        model[0].bias.requires_grad_(epoch <= 3)
        total = torch.zeros(2, device="cuda")
        for images, idx in loader:
            factor = 1. - step / cfg["steps"]
            for i, group in enumerate(optimizer.param_groups):
                group["lr"] = group["peak"] * (factor if i else max(0., 1. - step / (3 * len(loader))))
            model.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                scores = model(images.float().contiguous(memory_format=torch.channels_last))
                loss = F.cross_entropy(scores, labels[idx], label_smoothing=.2, reduction="none")
                loss = (loss * (1. + min(1., epoch / 10) * (weights[idx] - 1.))).mean()
            loss.backward()
            optimizer.step()
            muon_step(filters, buffers, args.rate * factor)
            total[0] += loss.detach()
            total[1] += (scores.detach().argmax(1) == labels[idx]).float().mean()
            step += 1
        if not torch.isfinite(total).all():
            raise ValueError("Non-finite training")
        point = dict(epoch=epoch, loss=float(total[0]/len(loader)), augmented=float(total[1]/len(loader)))
        if epoch % 5 == 0 or epoch >= args.epochs - 10:
            evaluator.load_state_dict(model.state_dict())
            correct = predict_logits(evaluator, x[review], cfg).argmax(1) == y[review]
            measures = {k: metric(correct[m[review]]) for k, m in groups.items()}
            val = metric(predict_logits(evaluator, vx, cfg).argmax(1) == vy)
            eligible = all(m["meets_95"] for m in measures.values())
            score = selection_key(eligible, val["correct"], measures["training_hard"]["correct"])
            if best is None or score > best:
                best = score
                torch.save(dict(model=evaluator.state_dict(), config=cfg, epoch=epoch), folder / "final.pt")
            point.update(validation=val, eligible=eligible, **measures)
        curve.append(point)
        write_json(run / "curve.json", curve)
        print(epoch, round(point["loss"], 4), round(point["augmented"], 4),
              point.get("validation", {}).get("correct"), point.get("training_hard", {}).get("correct"), flush=True)
    if step != cfg["steps"]:
        raise ValueError("Incomplete training")
    score_training(run, evaluator, x, y, cfg, groups, pixels, rows, review, curve)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--rate", type=float, default=.12)
    args = parser.parse_args()
    if args.epochs < 1 or not 0 < args.rate < 1:
        parser.error("Expected a positive epoch count and Muon learning rate in (0, 1)")
    train(args)
