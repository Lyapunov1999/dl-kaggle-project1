"""Build strictly held-out candidate evidence, without updating any classifier state."""
import csv
from pathlib import Path

import torch
import torch.nn.functional as F

from audit_generalization import load_series
from experiment import make_run_dir, write_json
from mistake_pool import DIGEST, dataset
from refresh_folds import SOURCE, START, START_SHA
from train_accuracy import read_json, sha256, training_normalization
from train_hard import stratified_folds


SHADOW = Path("runs/iterative_replay/20261220T013043Z_c2c96ef6")
FEATURES = ["logit", "prob", "gap", "view_std", "view_min", "view_max", "win_fraction",
            "mirror_delta", "shift_delta", "local_mean", "local_max", "local_std",
            "center", "positive_share", "proto_mid", "proto_final"]


def frozen(root, expected):
    if sha256(root / "96-small/final.pt") != expected:
        raise ValueError("Wrong frozen checkpoint")
    net, cfg = load_series(root, "96-small", DIGEST)
    net.eval().requires_grad_(False)
    return net, cfg


def snapshot(net):
    return {k: v.detach().clone() for k, v in net.state_dict().items()}


def unchanged(net, state):
    if (any(m.training for m in net.modules()) or any(p.requires_grad for p in net.parameters())
            or any(not torch.equal(state[k], v) for k, v in net.state_dict().items())):
        raise ValueError("Frozen parameters or buffers changed")


def describe(mid, last):
    return mid.float().mean((2, 3)), last.float().amax((2, 3))


def prototype(x, y):
    center = x.mean(0)
    unit = F.normalize(x - center)
    return center, F.normalize(torch.stack([unit[y == k].mean(0) for k in range(10)]))


@torch.inference_mode()
def build_bank(net, cfg, x, y):
    from train_airbench import normalized

    parts = []
    for batch in x.split(512):
        mid = net[:4](normalized(batch, cfg["mean"], cfg["std"]))
        parts.append(describe(mid, net[4](mid)))
    return [prototype(torch.cat(t), y.cuda()) for t in zip(*parts, strict=True)]


def project(mid, last, weight, scale, bank):
    """All output axes refer to classes or image locations, not fold-specific channels."""
    hidden = describe(mid, last)
    affinities = [F.normalize(h - mu) @ means.T for h, (mu, means) in zip(hidden, bank, strict=True)]
    local = F.linear(last.float().flatten(2).transpose(1, 2), weight.float()) * scale
    local = local - local.mean(2, keepdim=True)
    pooled = hidden[1]
    absolute = F.linear(pooled.abs(), weight.float().abs()).clamp_min(1e-6)
    signed = F.linear(pooled, weight.float())
    return torch.stack([local.mean(1), local.amax(1), local.std(1), local[:, 4],
                        .5 + .5 * signed / absolute, *affinities], dim=2)


def forward(net, pixels, bank=None):
    """Exactly the six FP16 views of Airbench, reusing intermediate activations."""
    padded = F.pad(pixels, (1,) * 4, mode="reflect")
    raw, visuals, views = None, [], []
    for image in (pixels, padded[:, :, :32, :32], padded[:, :, 2:, 2:]):
        for side in (image, image.flip(-1)):
            if bank is None:
                views.append(net(side))
                continue
            mid = net[:4](side)
            last = net[4](mid)
            views.append(net[5:](last))
            if len(views) <= 2:
                visuals.append(project(mid, last, net[7].weight, net[8].scale, bank))
                if raw is None:
                    raw = last.float().amax((2, 3))
    # Preserve upstream FP16 rounding, including ties.
    mirrors = [.5 * views[i] + .5 * views[i + 1] for i in (0, 2, 4)]
    z = (.5 * mirrors[0] + .5 * torch.stack(mirrors[1:]).mean(0)).float()
    if bank is None:
        return z
    v = torch.stack(views, 1).float()
    v = v - v.mean(2, keepdim=True)
    centered = z - z.mean(1, keepdim=True)
    stats = torch.stack([centered, z.softmax(1), z - z.amax(1, keepdim=True),
                         v.std(1), v.amin(1), v.amax(1), F.one_hot(v.argmax(2), 10).float().mean(1),
                         (v[:, 0] - v[:, 1]).abs(), v[:, :2].mean(1) - v[:, 2:].mean(1)], 2)
    return z, torch.cat([stats, torch.stack(visuals).mean(0)], 2), raw


@torch.inference_mode()
def extract(net, cfg, bank, x):
    from train_airbench import normalized

    result = [forward(net, normalized(b, cfg["mean"], cfg["std"]), bank) for b in x.split(2000)]
    z, f, raw = (torch.cat(t).cpu() for t in zip(*result, strict=True))
    if not torch.isfinite(f).all() or not torch.isfinite(z).all():
        raise ValueError("Nonfinite candidate evidence")
    return z, f, raw


def mean_corr(x, y):
    x, y = [t - t.mean(1, keepdim=True) for t in (x, y)]
    return float(F.cosine_similarity(x, y).mean())


def compatibility(ref, fold):
    z, f, raw = ref
    zz, ff, rr = fold
    return dict(top1_agreement=float((z.argmax(1) == zz.argmax(1)).float().mean()),
                raw_channel_corr=mean_corr(raw, rr), logit_corr=mean_corr(z, zz),
                class_corr={name: mean_corr(f[:, :, j], ff[:, :, j]) for j, name in enumerate(FEATURES)},
                mean_shift_in_reference_sd=dict(zip(FEATURES, ((ff.mean((0, 1)) - f.mean((0, 1))).abs()
                                                       / f.std((0, 1)).clamp_min(1e-6)).tolist())))


def main():
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark_limit = 3
    out = make_run_dir(Path("runs/candidates"))
    print("Run:", out, flush=True)
    (x, y), (vx, vy), split = dataset(SOURCE)
    lock = read_json(SHADOW / "initial.json")
    if (lock["split"] != DIGEST or lock["start"] != START_SHA or sha256(SHADOW / "split.json") != DIGEST
            or sha256(SHADOW / "initial/pool.pt") != lock["pool"]
            or sha256(SHADOW / "panel.json") != lock["panel"]):
        raise ValueError("Wrong OOF pool or panel")
    pool = torch.load(SHADOW / "initial/pool.pt", weights_only=True)
    folds = stratified_folds(y)
    if not torch.equal(folds, pool["folds"]):
        raise ValueError("Mismatched teacher assignments")
    net, cfg = frozen(START, START_SHA)
    state = snapshot(net)
    bank = build_bank(net, cfg, x, y)
    torch.save([(a.cpu(), b.cpu()) for a, b in bank], out / "bank.pt")
    ref = extract(net, cfg, bank, vx)
    unchanged(net, state)
    with (SOURCE / "validation.csv").open(newline="") as file:
        records = list(csv.DictReader(file))
    if (split["val_ids"] != [int(r["id"]) for r in records]
            or ref[0].argmax(1).tolist() != [int(r["replay"]) for r in records]):
        raise ValueError("Development baseline did not reproduce")
    hard = torch.isin(torch.tensor(split["val_ids"]), torch.tensor(read_json(SHADOW / "panel.json")["hard_ids"]))
    if int(hard.sum()) != 108:
        raise ValueError("Unexpected development slice")
    torch.save(dict(z=ref[0], f=ref[1], y=vy, hard=hard, ids=split["val_ids"]), out / "dev.pt")
    print("Frozen development baseline", int((ref[0].argmax(1) == vy).sum()), flush=True)
    z, f = torch.empty(len(y), 10), torch.empty(len(y), 10, len(FEATURES))
    seen = torch.zeros_like(y)
    audit = []
    for i in range(3):
        key = f"outer{i}"
        net, cfg = frozen(SHADOW / "initial" / key, lock["shadows"][key])
        state = snapshot(net)
        hold = folds == i
        if cfg["fold"] != i or cfg["arm"] != "outer" or int(hold.sum()) != 15000:
            raise ValueError("Wrong fold model")
        if training_normalization(x[~hold]) != (cfg["mean"], cfg["std"]):
            raise ValueError("Fold normalization mismatch")
        bank = build_bank(net, cfg, x[~hold], y[~hold])
        z[hold], f[hold], _ = extract(net, cfg, bank, x[hold])
        seen[hold] += 1
        audit.append(compatibility(ref, extract(net, cfg, bank, vx)))
        unchanged(net, state)
        print(key, "OOF", int((z[hold].argmax(1) == y[hold]).sum()), "raw vs projected",
              audit[-1]["raw_channel_corr"], audit[-1]["class_corr"]["proto_final"], flush=True)
    if not (seen == 1).all() or not torch.equal(z.argmax(1), pool["before"]):
        raise ValueError("Out-of-fold replay differs from archive")
    torch.save(dict(z=z, f=f, y=y, ids=split["train_ids"], folds=folds), out / "oof.pt")
    write_json(out / "features.json", dict(baseline=START_SHA, split=DIGEST, teachers=lock["shadows"],
               names=FEATURES, compatibility=audit, frozen_state_checked=True, panel=lock["panel"],
               hashes={name: sha256(out / name) for name in ("dev.pt", "oof.pt", "bank.pt")}))


if __name__ == "__main__":
    main()
