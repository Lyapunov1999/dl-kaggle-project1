"""Paired balanced control and capped 75:25 OOF-error replay, with fixed final checkpoints."""
import argparse
import csv
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from audit_generalization import load_series
from compare_accuracy import paired_deltas
from data import CLASS_NAMES
from experiment import write_json
from fast_cifar import augment_batch
from mistake_pool import DIGEST, dataset, verify_oof
from score_airbench import predict_logits
from train_accuracy import read_json, sha256


ARMS = ("baseline", "balanced", "replay")
BATCH = 400
CAP = 8
MAX_STEPS = 90
SEED = 771
PEAK = .02


def sample_stream(indices, quota, steps, gen):
    """One shuffled ring: no within-batch repeats and exposures differ by at most one."""
    if len(indices) < quota:
        raise ValueError("Insufficient distinct images for a single batch")
    cycle = indices[torch.randperm(len(indices), generator=gen)]
    return cycle[torch.arange(steps * quota) % len(cycle)].reshape(steps, quota)


def plans(y, wrong, *, cap=CAP, max_steps=MAX_STEPS):
    if wrong.dtype != torch.bool or wrong.shape != y.shape or y.unique().tolist() != list(range(10)):
        raise ValueError("Expected ten classes and an aligned OOF error mask")
    n = int(y[wrong].bincount(minlength=10).min())
    steps = min(max_steps, cap * n // 10)
    if steps < 1:
        raise ValueError("Cannot meet replay cap")
    streams = {"balanced": [], "replay": []}
    for k in range(10):
        idx = torch.where(y == k)[0]
        gen = torch.Generator().manual_seed(SEED + k)
        streams["balanced"].append(sample_stream(idx, 40, steps, gen))
        streams["replay"].extend((sample_stream(idx[~wrong[idx]], 30, steps, gen),
                                  sample_stream(idx[wrong[idx]], 10, steps, gen)))
    shuffle = torch.rand((steps, BATCH), generator=torch.Generator().manual_seed(SEED + 10)).argsort(1)
    result = {name: torch.cat(blocks, 1).gather(1, shuffle) for name, blocks in streams.items()}
    if not torch.equal(y[result["balanced"]], y[result["replay"]]):
        raise ValueError("Class order differs across arms")
    return result


def audit_plan(draw, y, wrong, arm, cap=CAP):
    if draw.shape[1] != BATCH or draw.min() < 0 or draw.max() >= len(y):
        raise ValueError("Out-of-pool draw")
    if (draw.sort(1).values.diff(dim=1) == 0).any():
        raise ValueError("Repeated sample in a batch")
    classes = F.one_hot(y[draw], 10)
    if not (classes.sum(1) == 40).all():
        raise ValueError("Unbalanced batch")
    mistakes = (classes * wrong[draw].unsqueeze(-1)).sum(1)
    if arm == "replay" and not (mistakes == 10).all():
        raise ValueError("Not a 75:25 batch")
    freq = draw.flatten().bincount(minlength=len(y))
    if freq[wrong].max() > cap:
        raise ValueError("Global replay cap exceeded")
    return dict(steps=len(draw), total=draw.numel(), unique=int((freq > 0).sum()),
                mistake_draws=int(mistakes.sum()), distinct_mistakes=int((freq[wrong] > 0).sum()),
                max_per_mistake=int(freq[wrong].max()), mistakes_by_class=mistakes.sum(0).tolist(),
                max_by_class=[int(freq[wrong & (y == k)].max()) for k in range(10)])


def metrics(y, pred):
    if pred.shape != y.shape or not ((pred >= 0) & (pred < 10)).all():
        raise ValueError("Invalid predictions")
    matrix = torch.bincount(10 * y + pred, minlength=100).view(10, 10)
    counts = matrix.sum(1)
    if (counts == 0).any():
        raise ValueError("Missing evaluation class")
    recall = matrix.diag().double() / counts
    return dict(correct=int(matrix.trace()), total=len(y), accuracy=int(matrix.trace()) / len(y),
                recall=dict(zip(CLASS_NAMES, recall.tolist())), worst_recall=float(recall.min()),
                worst_classes=[CLASS_NAMES[i] for i in torch.where(recall == recall.min())[0].tolist()],
                confusion_true_by_pred=matrix.tolist())


def tune(run, arm, training, draw, pool, plan):
    from train_airbench import build_net, normalized

    folder = run / arm / "96-small"
    folder.mkdir(parents=True)
    parent = run / "baseline"
    if sha256(parent / "96-small/final.pt") != pool["baseline_sha256"]:
        raise ValueError("Parent checkpoint changed")
    model, cfg = load_series(parent, "96-small", DIGEST)
    # Unfreeze the whole network, including the normally fixed whitening and BN scales.
    model.float().requires_grad_(True).train()
    initial = {k: p.detach().clone() for k, p in model.named_parameters()}
    optimizer = torch.optim.SGD(model.parameters(), lr=PEAK, momentum=.85, nesterov=True)
    x, y = training
    pixels = normalized(x, cfg["mean"], cfg["std"])
    labels = y.cuda()
    torch.manual_seed(SEED)
    logs = []
    for step, idx in enumerate(draw.cuda()):
        rate = PEAK * (.02 + .98 * (1 + math.cos(math.pi * step / max(1, len(draw) - 1))) / 2)
        optimizer.param_groups[0]["lr"] = rate
        optimizer.zero_grad(set_to_none=True)
        batch = augment_batch(pixels[idx], translate=3, cutout=8)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(batch.float())
            loss = F.cross_entropy(logits, labels[idx], label_smoothing=.12)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite loss")
        loss.backward()
        if step == 0 and any(p.grad is None for p in model.parameters()):
            raise ValueError("Disconnected parameter")
        optimizer.step()
        logs.append((step + 1, rate, loss.item(), (logits.argmax(1) == labels[idx]).float().mean().item()))
    with (folder / "metrics.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["step", "lr", "loss", "augmented_accuracy"])
        writer.writerows(logs)
    # Round back to the reference inference precision; check the actual exported tensors.
    export = build_net("96-small")
    export.load_state_dict(model.state_dict())
    changes = {k: float((p.detach().float() - initial[k]).norm()) for k, p in export.named_parameters()}
    if not all(math.isfinite(d) and d > 0 for d in changes.values()):
        raise ValueError("Some saved parameters did not receive a finite update")
    refinement = dict(parent_sha256=pool["baseline_sha256"], oof_sha256=pool["oof_sha256"],
                      plan_sha256=sha256(run / "plans.pt"), draws=plan, seed=SEED, batch_size=BATCH,
                      steps=len(logs), learning_rate=PEAK, final_lr=logs[-1][1], schedule="cosine",
                      optimizer="Nesterov SGD", momentum=.85, smoothing=.12, translate=3, cutout=8,
                      precision="FP32 master, BF16 autocast", trainable=sum(p.numel() for p in model.parameters()),
                      parameter_update_l2=changes)
    # Keep only the architecture and inference recipe, not the parent's optimizer or draw.
    shared = ("variant", "parameters", "widths", "mean", "std", "tta", "split_sha256")
    cfg = {k: cfg[k] for k in shared}
    cfg.update(arm=arm, refinement=refinement, steps=len(logs), seed=SEED,
               torch_version=str(torch.__version__), device=torch.cuda.get_device_name())
    write_json(folder / "config.json", cfg)
    torch.save({"model": export.state_dict(), "config": cfg}, folder / "final.pt")
    print(arm, len(logs), "updates;", len(changes), "parameter tensors changed", flush=True)


def predictions(run, x, hashes):
    results = {}
    for arm in ARMS:
        if sha256(run / arm / "96-small/final.pt") != hashes[arm]:
            raise ValueError("Checkpoint mismatch")
        model, cfg = load_series(run / arm, "96-small", DIGEST)
        results[arm] = predict_logits(model, x, cfg).argmax(1)
    return results


def compare(output, ids, y, pred):
    with output.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "truth", *ARMS])
        writer.writerows(zip(ids, y.tolist(), *(pred[k].tolist() for k in ARMS), strict=True))
    groups = {"all": torch.ones_like(y, dtype=torch.bool)}
    result = {k: metrics(y, pred[k]) for k in ARMS}
    result["replay_vs_balanced"] = paired_deltas({"tta": pred["balanced"]}, {"tta": pred["replay"]},
                                                 y, groups)["tta"]["all"]
    return result


def run_pair(run):
    training, dev, split = dataset(run)
    y = training[1]
    pool = read_json(run / "pool.json")
    if (pool["oof_sha256"] != sha256(run / "oof.csv") or pool["split_sha256"] != DIGEST or
            pool["fold_sha256"] != [sha256(run / f"fold{k}.pt") for k in range(3)]):
        raise ValueError("Training pool changed")
    pred, _ = verify_oof(run, y)
    wrong = pred != y
    if int(wrong.sum()) != pool["mistakes"]:
        raise ValueError("Wrong mistake count")
    draws = plans(y, wrong)
    checks = {k: audit_plan(v, y, wrong, k) for k, v in draws.items()}
    if any((run / arm).exists() for arm in draws):
        raise FileExistsError("Use a new run to avoid replacing fine-tuned weights")
    ids = torch.tensor(split["train_ids"])
    torch.save({k: ids[v] for k, v in draws.items()}, run / "plans.pt")
    write_json(run / "sampling.json", dict(cap=CAP, max_steps=MAX_STEPS, **checks))
    print(checks, flush=True)
    for arm, draw in draws.items():
        tune(run, arm, training, draw, pool, checks[arm])
    hashes = {arm: sha256(run / arm / "96-small/final.pt") for arm in ARMS}
    pred = predictions(run, dev[0], hashes)
    original = torch.load(run / "baseline/96-small/validation.pt", weights_only=True)
    if not torch.equal(original.argmax(1), pred["baseline"]):
        raise ValueError("Baseline validation mismatch")
    result = compare(run / "validation.csv", split["val_ids"], dev[1], pred)
    write_json(run / "validation.json", dict(checkpoints=hashes, split_sha256=DIGEST, scores=result))
    for arm in ARMS:
        print(arm, result[arm]["accuracy"], result[arm]["recall"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark_limit = 3
    run_pair(args.run)
