"""Frozen versus jointly trained ten-class corrections. No evaluation-set data here."""
import csv
import math
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from candidate_features import SHADOW, extract, frozen, project, snapshot, unchanged
from experiment import make_run_dir, write_json
from fast_cifar import augment_batch
from mistake_pool import DIGEST, dataset
from refresh_folds import SOURCE, START, START_SHA
from train_accuracy import read_json, sha256
from train_hard import stratified_folds


CACHE = Path("runs/candidates/20261220T015049Z_58b9755c")
MANIFEST_SHA = "86722e5e2e4566b3351c18deff30800cb5448c167677bdb62364f4d71741c978"
SEEDS = (1729, 2843, 3911)
ARMS = ("A", "FT", "B")
SCALES = (.25, .5, 1., 1.5)
EPOCHS, BATCH = 5, 500
BASE_LR, HEAD_LR = .001, .002
TEMPERATURE = 2.


class Residual(nn.Module):
    """Tokens stay in class-ID order. No Top-K mask, ranking or test-time exclusion."""
    def __init__(self):
        super().__init__()
        self.register_buffer("mu", torch.zeros(10))
        self.register_buffer("sd", torch.ones(10))
        self.embedding = nn.Embedding(10, 8)
        self.encoder = nn.Sequential(nn.Linear(28, 48), nn.LayerNorm(48), nn.GELU())
        self.qkv = nn.Linear(48, 144)
        self.readout = nn.Sequential(nn.Linear(144, 48), nn.GELU(), nn.Dropout(.1), nn.Linear(48, 1))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(self, z, evidence):
        features = ((evidence - self.mu) / self.sd).clamp(-6, 6)
        context = (z - z.mean(1, keepdim=True))[:, None].expand(-1, 10, -1)
        classes = self.embedding.weight[None].expand(len(z), -1, -1)
        h = self.encoder(torch.cat((features, context, classes), 2))
        q, k, v = self.qkv(h).chunk(3, dim=2)
        a = ((q @ k.transpose(1, 2)) / math.sqrt(48)).softmax(2) @ v
        delta = self.readout(torch.cat((h, a, h - a), 2)).squeeze(2)
        return delta - delta.mean(1, keepdim=True)


def evidence(z, projected):
    common = torch.stack((z - z.mean(1, keepdim=True), z.softmax(1), z - z.amax(1, keepdim=True)), 2)
    return torch.cat((common, projected), dim=2)


def oof_weights(z, y):
    rank = (z.argsort(dim=1, descending=True, stable=True) == y[:, None]).long().argmax(1)
    return torch.where(rank == 0, 1., torch.where(rank < 5, 2., 1.25))


def weighted_ce(z, y, w, smoothing=0.):
    return (F.cross_entropy(z, y, label_smoothing=smoothing, reduction="none") * w).sum() / w.sum()


def distill(student, teacher):
    t = TEMPERATURE
    return F.kl_div((student/t).log_softmax(1), (teacher.detach()/t).softmax(1), reduction="batchmean") * t*t


def cache():
    if sha256(CACHE / "features.json") != MANIFEST_SHA:
        raise ValueError("Changed OOF manifest")
    manifest = read_json(CACHE / "features.json")
    if (manifest["baseline"] != START_SHA or manifest["split"] != DIGEST
            or manifest["panel"] != sha256(SHADOW / "panel.json")
            or any(sha256(CACHE / k) != v for k, v in manifest["hashes"].items())):
        raise ValueError("Unexpected feature cache")
    (x, y), (vx, vy), split = dataset(SOURCE)
    oof, dev, bank = [torch.load(CACHE / p, weights_only=True) for p in ("oof.pt", "dev.pt", "bank.pt")]
    if (oof["ids"] != split["train_ids"] or dev["ids"] != split["val_ids"]
            or not torch.equal(oof["folds"], stratified_folds(y)) or not torch.equal(oof["y"], y)
            or not torch.equal(dev["y"], vy) or set(oof["ids"]) & set(dev["ids"])):
        raise ValueError("Fold or split mismatch")
    z = oof["z"].cuda()
    f = evidence(z, oof["f"][:, :, 9:].cuda())
    return x, y.cuda(), z, f, vx, dev, [(mu.cuda(), p.cuda()) for mu, p in bank]


def student_forward(net, inputs, bank):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        mid = net[:4](inputs.float())
        last = net[4](mid)
        z = net[5:](last).float()
    return z, evidence(z, project(mid, last, net[7].weight, net[8].scale, bank))


def audit_state(net, initial):
    if any(m.training for m in net.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)):
        raise ValueError("BN in training mode")
    for name, b in net.named_buffers():
        if not torch.equal(initial[name], b):
            raise ValueError(f"Changed running buffer {name}")
    return {name: float((p.detach().float() - initial[name].float()).norm()) for name, p in net.named_parameters()}


def fit(run, arm, seed, data, teacher, teacher_state):
    from train_airbench import normalized, build_net

    x, y, z, f, vx, dev, bank = data
    out = run / f"{arm}_{seed}"
    out.mkdir()
    net, cfg = frozen(START, START_SHA)
    initial = snapshot(net)
    if arm != "A":
        # eval pins BN buffers, not gradients. Include whitening and original head.
        net.float().requires_grad_(True).eval()
        pixels = normalized(x, cfg["mean"], cfg["std"])
        opt_net = torch.optim.SGD(net.parameters(), lr=BASE_LR, momentum=.85, nesterov=True)
    torch.manual_seed(seed)
    head = None
    if arm != "FT":
        head = Residual().cuda()
        head.mu.copy_(f.mean((0, 1)))
        head.sd.copy_(f.std((0, 1)).clamp_min(1e-5))
        if not torch.equal(z[:64], z[:64] + head(z[:64], f[:64])):
            raise ValueError("Nonzero initial correction")
        opt_head = torch.optim.AdamW(head.parameters(), lr=HEAD_LR, weight_decay=.01)
    params = sum(p.numel() for p in net.parameters()) + (0 if head is None else sum(p.numel() for p in head.parameters()))
    if params > 5_000_000:
        raise ValueError("Deployment budget exceeded")
    weights = oof_weights(z, y)
    steps = EPOCHS * (len(y) // BATCH)
    rng = torch.Generator(device="cuda").manual_seed(seed)
    torch.cuda.synchronize()
    start = time.perf_counter()
    step = 0
    with (out / "training.csv").open("w", newline="") as file:
        log = csv.writer(file)
        log.writerow(["epoch", "step", "base_lr", "residual_lr", "oof_ce", "final_ce", "original_ce", "kd", "loss", "seconds"])
        for epoch in range(EPOCHS):
            totals = torch.zeros(5, device="cuda")
            for idx in torch.randperm(len(y), device="cuda", generator=rng).split(BATCH):
                scale = .05 + .95 * (1 + math.cos(math.pi * step / (steps - 1))) / 2
                target, w = y[idx], weights[idx]
                zero = z.new_zeros(())
                oof_ce = final_ce = original_ce = kd = zero
                if arm != "A":
                    opt_net.zero_grad(set_to_none=True)
                    opt_net.param_groups[0]["lr"] = BASE_LR * scale
                    # Reset separately so dropout cannot change the matched image augmentations.
                    torch.cuda.manual_seed(seed * 10000 + step)
                    inputs = augment_batch(pixels[idx], translate=3, cutout=8)
                if head is not None:
                    opt_head.zero_grad(set_to_none=True)
                    opt_head.param_groups[0]["lr"] = HEAD_LR * scale
                    torch.cuda.manual_seed(50000000 + seed * 10000 + step)
                    oof_ce = weighted_ce(z[idx] + head(z[idx], f[idx]), target, w)
                if arm == "B":
                    raw, visual = student_forward(net, inputs, bank)
                    final = raw + head(raw, visual)
                    with torch.no_grad():
                        gold = teacher(inputs).float()
                    original_ce = F.cross_entropy(raw, target, label_smoothing=.12)
                    final_ce = weighted_ce(final, target, w, smoothing=.12)
                    kd = distill(final, gold)
                    loss = .5 * (original_ce + final_ce + kd + oof_ce)
                elif arm == "FT":
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        raw = net(inputs.float()).float()
                    loss = original_ce = F.cross_entropy(raw, target, label_smoothing=.12)
                else:
                    loss = oof_ce
                loss.backward()
                if arm != "A":
                    if step == 0 and any(p.grad is None for p in net.parameters()):
                        raise ValueError("Disconnected backbone or classification head")
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 5., error_if_nonfinite=True)
                    opt_net.step()
                if head is not None:
                    torch.nn.utils.clip_grad_norm_(head.parameters(), 2., error_if_nonfinite=True)
                    opt_head.step()
                totals += torch.stack((oof_ce, final_ce, original_ce, kd, loss)).detach()
                step += 1
            vals = (totals / (len(y) // BATCH)).tolist()
            log.writerow([epoch + 1, step, BASE_LR * scale if arm != "A" else 0.,
                          HEAD_LR * scale if head is not None else 0., *vals, time.perf_counter() - start])
            file.flush()
            print(arm, seed, epoch + 1, round(vals[-1], 5), flush=True)
    torch.cuda.synchronize()
    duration = time.perf_counter() - start
    if step != steps:
        raise ValueError("Step mismatch")
    unchanged(teacher, teacher_state)
    if arm == "A":
        unchanged(net, initial)
        export = net
    else:
        audit_state(net, initial)
        export = build_net("96-small").eval().requires_grad_(False)
        export.load_state_dict(net.state_dict())
    changes = audit_state(export, initial)
    if arm != "A" and (changes["7.weight"] == 0 or changes["4.conv3.weight"] == 0):
        raise ValueError("No effective joint update")
    with torch.no_grad():
        if arm == "A":
            vz, vf = dev["z"], dev["f"]
        else:
            vz, vf, _ = extract(export, cfg, bank, vx)
        delta = torch.zeros_like(vz) if head is None else head.eval()(vz.cuda(), evidence(vz, vf[:, :, 9:]).cuda()).cpu()
    torch.save(dict(z=vz, delta=delta), out / "dev.pt")
    torch.save(dict(backbone=None if arm == "A" else export.state_dict(),
                    head=None if head is None else head.state_dict(), arm=arm, seed=seed,
                    parent=START_SHA), out / "model.pt")
    info = dict(seed=seed, arm=arm, steps=steps, seconds=duration, params=params, parent=START_SHA,
                trainable=sum(p.numel() for p in net.parameters() if p.requires_grad) +
                          (sum(p.numel() for p in head.parameters()) if head is not None else 0),
                bn_buffers_unchanged=True, parameter_update_l2=changes, sha256=sha256(out / "model.pt"),
                dev_sha256=sha256(out / "dev.pt"))
    write_json(out / "config.json", info)
    print("Saved", arm, seed, duration, flush=True)


def main():
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark_limit = 3
    run = make_run_dir(Path("runs/residual"))
    print("Run:", run, flush=True)
    data = cache()
    teacher, _ = frozen(START, START_SHA)
    state = snapshot(teacher)
    write_json(run / "config.json", dict(parent=START_SHA, split=DIGEST, cache=str(CACHE), manifest=MANIFEST_SHA,
               seeds=SEEDS, arms=ARMS, epochs=EPOCHS, batch=BATCH, base_lr=BASE_LR, residual_lr=HEAD_LR,
               base_optimizer="SGD Nesterov momentum .85", head_optimizer="AdamW wd .01", temperature=TEMPERATURE,
               label_smoothing=.12, class_rank_weights=[1., 2., 1.25], scales=SCALES, train_lambda=1.,
               B_loss=".5*(weighted OOF CE + weighted final CE + original CE + T^2 KL(teacher || final))",
               bn="running stats frozen for all; affine trainable for FT and B only",
               selection="one positive scale per arm across seeds: maximize development hard hits subject to no "
                         "decrease of ordinary correct count in aggregate, then overall and smaller lambda; if none "
                         "pass, minimize ordinary loss then maximize hard. Keep lambda zero as reference.",
               device=torch.cuda.get_device_name(), torch_version=str(torch.__version__)))
    for seed in SEEDS:
        for arm in ARMS:
            fit(run, arm, seed, data, teacher, state)
    unchanged(teacher, state)


if __name__ == "__main__":
    main()
