"""Cheap frozen-feature probe, not end-to-end training of a new backbone.

Multi-proxy scores: Liu et al., AAAI 2021, equations 7–12.
https://ojs.aaai.org/index.php/AAAI/article/view/17045
"""

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from accuracy_data import load_data
from audit_generalization import cohorts, load_series
from compare_accuracy import paired_deltas, write_report
from score_airbench import accuracy
from train_accuracy import read_json, sha256


def transport_scores(features, proxies):
    # features: batch x positions x channels; proxies: classes x prototypes x channels.
    dot = torch.einsum("bnc,kpc->bknp", features, proxies)
    cosine = torch.einsum("bnc,kpc->bknp", F.normalize(features, dim=-1), F.normalize(proxies, dim=-1))
    # The constant exp(-1 / epsilon) cancels under row/column normalization.
    flow = (cosine / .1).exp()
    for _ in range(8):
        flow = flow / (flow.sum(-1, keepdim=True) * features.size(1))
        flow = flow / (flow.sum(-2, keepdim=True) * proxies.size(1))
    return (flow * dot).sum((-2, -1))


def classify(features, weights, method):
    if method == "transport":
        return transport_scores(features, weights)
    pooled = features.amax(1) if method == "max" else features.mean(1)
    return F.linear(pooled, weights[:, 0])


@torch.no_grad()
def extract(backbone, images, cfg):
    from train_airbench import normalized
    return torch.cat([backbone(normalized(batch, cfg["mean"], cfg["std"])).flatten(2).transpose(1, 2)
                      for batch in images.split(512)])


def fit_head(train, labels, views, method, seed):
    torch.manual_seed(seed)
    width = train.size(-1)
    weights = nn.Parameter(torch.randn(10, 4 if method == "transport" else 1, width, device="cuda") / width**.5)
    optimizer = torch.optim.AdamW([weights], lr=.005)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 10)
    generator = torch.Generator(device="cuda").manual_seed(seed)
    for _ in range(10):
        for idx in torch.randperm(len(train), device="cuda", generator=generator).split(1024):
            scores = classify(train[idx].float(), weights, method)
            loss = F.cross_entropy(scores, labels[idx], label_smoothing=.2)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        schedule.step()
    with torch.no_grad():
        logits = [classify(x.float(), weights, method) for x in views]
        tta = (logits[0] + logits[1]) / 4 + sum(logits[2:]) / 8
        if not torch.isfinite(tta).all():
            raise RuntimeError("Non-finite probe logits")
        return tta.argmax(1).cpu()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--history", type=Path, default=Path("outputs/airbench_study/comparison.json"))
    args = parser.parse_args()
    if args.output.suffix != ".json" or args.output.exists():
        parser.error("Choose a new .json report path")
    torch.set_num_threads(8)
    (train_x, train_y), (val_x, val_y), unused, split = load_data(cache_path="outputs/accuracy_pixels.pt")
    del unused
    manifest = args.series / "split.json"
    if read_json(manifest) != split:
        raise ValueError("Dataset changed since training")
    groups = cohorts(split["val_ids"], read_json(args.history), sha256(manifest))
    model, cfg = load_series(args.series, "96-small", sha256(manifest))
    backbone = model[:-4].requires_grad_(False).eval()
    train = extract(backbone, train_x, cfg)
    labels = train_y.cuda()
    padded = F.pad(val_x, (1,) * 4, mode="reflect")
    views = [extract(backbone, view, cfg) for x in (val_x, padded[:, :, :-2, :-2], padded[:, :, 2:, 2:])
             for view in (x, x.flip(-1))]
    report = {"frozen_checkpoint": sha256(args.series / "96-small/final.pt"),
              "scope": "fixed 96-small backbone, validation only", "train_shape": list(train.shape),
              "seeds": {}}
    for seed in (2026, 1409, 701):
        row = {}
        for method in ("max", "mean", "transport"):
            pred = fit_head(train, labels, views, method, seed)
            if method == "max":
                reference = pred
            scores = {k: accuracy((pred == val_y)[mask]) for k, mask in groups.items()}
            row[method] = {"scores": scores, "vs_refit_max": paired_deltas(
                {"tta": reference}, {"tta": pred}, val_y, groups)["tta"]}
            print(seed, method, {k: v["correct"] for k, v in scores.items()}, flush=True)
        report["seeds"][seed] = row
        write_report(args.output, report)


if __name__ == "__main__":
    main()
