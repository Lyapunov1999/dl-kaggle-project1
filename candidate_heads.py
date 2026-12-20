"""Train independent residual candidate-interaction heads on frozen OOF evidence."""
import argparse
import csv
import math
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from candidate_features import FEATURES
from candidate_metrics import evaluate
from data import CLASS_NAMES
from experiment import write_json
from refresh_folds import START_SHA
from train_accuracy import read_json, sha256


KS = (2, 3, 5)
LOSSES = ("ce", "pair", "joint")
GATES = (-1., .1, .2, .35, .5, .75, 1., 1.5, 2., 3., 100.)
# Exclude the weakest two cross-fold view-difference channels.
KEEP = [i for i, name in enumerate(FEATURES) if name not in ("mirror_delta", "shift_delta")]
SEED, EPOCHS, BATCH = 4043, 20, 512


def candidates(z, k):
    return z.argsort(dim=1, descending=True, stable=True)[:, :k]


def margin(z):
    return -z.topk(2, dim=1).values.diff(dim=1).flatten()


class CandidateHead(nn.Module):
    """Self-attention compares candidates, then a shared MLP corrects the original score."""
    def __init__(self, k):
        super().__init__()
        self.k = k
        self.register_buffer("mu", torch.zeros(len(KEEP)))
        self.register_buffer("sd", torch.ones(len(KEEP)))
        self.register_buffer("keep", torch.tensor(KEEP))
        self.class_id = nn.Embedding(10, 8)
        self.rank_id = nn.Embedding(5, 4)
        self.encode = nn.Sequential(nn.Linear(len(KEEP) + 10 + 8 + 4, 48), nn.LayerNorm(48), nn.GELU())
        self.qkv = nn.Linear(48, 144)
        self.delta = nn.Sequential(nn.Linear(144, 48), nn.GELU(), nn.Dropout(.12), nn.Linear(48, 1))
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)

    def forward(self, z, f):
        ids = candidates(z, self.k)
        selected = f.gather(1, ids.unsqueeze(-1).expand(-1, -1, f.shape[2])).index_select(2, self.keep)
        visual = ((selected - self.mu) / self.sd).clamp(-6, 6)
        context = (z - z.mean(1, keepdim=True)).unsqueeze(1).expand(-1, self.k, -1)
        position = self.rank_id.weight[:self.k].unsqueeze(0).expand(len(z), -1, -1)
        token = self.encode(torch.cat([visual, context, self.class_id(ids), position], dim=2))
        q, key, value = self.qkv(token).chunk(3, dim=-1)
        attended = ((q @ key.transpose(1, 2)) / math.sqrt(48)).softmax(2) @ value
        correction = self.delta(torch.cat([token, attended, token - attended], dim=2)).squeeze(2)
        return z.gather(1, ids) + correction


def objective(scores, ids, y, mode):
    matches = ids == y[:, None]
    valid = matches.any(1)
    # No sentinel target is ever sent to cross entropy for an uncovered sample.
    row, target = torch.where(matches)
    if len(row) == 0:
        return scores.sum() * 0
    z = scores[row]
    ce = F.cross_entropy(z, target, reduction="none")
    gap = z - z.gather(1, target[:, None])
    pair = F.softplus(.5 + gap).masked_fill(matches[valid], 0).sum(1) / (z.size(1) - 1)
    loss = {"ce": ce, "pair": pair, "joint": .5 * (ce + pair)}[mode]
    weight = torch.where(target == 0, 1., 1.6)
    return (loss * weight).sum() / weight.sum()


def dev_record(z, scores, y, hard, cutoff):
    order = candidates(z, scores.shape[1])
    base = order[:, 0]
    gate = margin(z) <= cutoff
    new = torch.where(gate, order.gather(1, scores.argmax(1, keepdim=True)).flatten(), base)
    correct = new == y
    return dict(cutoff=cutoff, correct=int(correct.sum()), hard=int(correct[hard].sum()),
                fixes=int(((base != y) & correct).sum()), breaks=int(((base == y) & ~correct).sum()),
                eligible=int(gate.sum()))


def quality(record):
    return record["correct"], record["hard"], -record["breaks"]


def active_gate(row):
    """A separate operating point, not the recommendation when the off switch wins."""
    return max((g for g in row["gates"] if 0 < g["cutoff"] < 100), key=quality)


def load_head(folder):
    saved = torch.load(folder / "best.pt", weights_only=True, map_location="cpu")
    head = CandidateHead(saved["k"])
    head.load_state_dict(saved["state"])
    return head.cuda().eval().requires_grad_(False)


def train_one(run, k, mode, train, dev):
    out = run / f"top{k}" / mode
    out.mkdir(parents=True)
    torch.manual_seed(SEED)
    gen = torch.Generator(device="cuda").manual_seed(SEED)
    z, f, y = (train[key].cuda() for key in ("z", "f", "y"))
    vz, vf = dev["z"].cuda(), dev["f"].cuda()
    head = CandidateHead(k).cuda()
    values = f[:, :, KEEP]
    head.mu.copy_(values.mean((0, 1)))
    head.sd.copy_(values.std((0, 1)).clamp_min(1e-5))
    ids = candidates(z, k)
    valid = (ids == y[:, None]).any(1)
    config = dict(k=k, objective=mode, params=sum(p.numel() for p in head.parameters()),
                  covered=int(valid.sum()), rank1=int((ids[:, 0] == y).sum()),
                  alternatives=int((valid & (ids[:, 0] != y)).sum()), outside=int((~valid).sum()))
    write_json(out / "config.json", config)
    opt = torch.optim.AdamW(head.parameters(), lr=.002, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=.0001)
    best = None
    with (out / "training.csv").open("w", newline="") as file:
        log = csv.writer(file)
        log.writerow(["epoch", "lr", "loss", "dev_correct", "dev_hard", "fixes", "breaks", "seconds"])
        for epoch in range(1, EPOCHS + 1):
            start = time.perf_counter()
            head.train()
            losses = []
            for i in torch.randperm(len(z), device="cuda", generator=gen).split(BATCH):
                opt.zero_grad(set_to_none=True)
                loss = objective(head(z[i], f[i]), ids[i], y[i], mode)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), max_norm=2., error_if_nonfinite=True)
                opt.step()
                losses.append(loss.detach())
            head.eval()
            with torch.no_grad():
                scores = head(vz, vf).cpu()
            result = dev_record(dev["z"], scores, dev["y"], dev["hard"], 100.)
            log.writerow([epoch, opt.param_groups[0]["lr"], float(torch.stack(losses).mean()),
                          result["correct"], result["hard"], result["fixes"], result["breaks"],
                          time.perf_counter() - start])
            file.flush()
            schedule.step()
            if best is None or quality(result) > quality(best):
                best = dict(result, epoch=epoch)
                torch.save(dict(k=k, state=head.state_dict()), out / "best.pt")
    head = load_head(out)
    with torch.no_grad():
        scores = head(vz, vf).cpu()
    gates = [dev_record(dev["z"], scores, dev["y"], dev["hard"], t) for t in GATES]
    gated = max(gates, key=quality)
    if quality(gates[-1]) != quality(best):
        raise ValueError("Reloaded predictions changed")
    record = dict(**config, epoch=best["epoch"], direct=best, gated=gated, gates=gates,
                  sha256=sha256(out / "best.pt"))
    write_json(out / "selection.json", record)
    print(k, mode, "epoch", best["epoch"], "direct", best["correct"], best["hard"],
          "gated", gated["correct"], gated["hard"], "cut", gated["cutoff"], flush=True)
    return record


def log_evaluation(folder, split_name, batch, scores, cutoff):
    return evaluate(batch["ids"], batch["y"], batch["z"], scores, margin(batch["z"]) <= cutoff,
                    batch.get("hard"), scores.size(1), folder / f"{split_name}.csv", batch.get("folds"))


def train_all(run):
    manifest = read_json(run / "features.json")
    if manifest["baseline"] != START_SHA or any(sha256(run / key) != val for key, val in manifest["hashes"].items()):
        raise ValueError("Changed features")
    train, dev = [torch.load(run / name, weights_only=True) for name in ("oof.pt", "dev.pt")]
    if set(train["ids"]) & set(dev["ids"]):
        raise ValueError("Overlapping samples")
    config = dict(seed=SEED, epochs=EPOCHS, batch=BATCH, lr=.002, lr_end=.0001, schedule="cosine",
                  optimizer="AdamW", weight_decay=.01, dropout=.12, ce_pair_weights=[.5, .5],
                  alternative_weight=1.6, pair_margin=.5, grad_clip=2, retained_features=[FEATURES[j] for j in KEEP],
                  heads=list(KS), losses=list(LOSSES), gate_thresholds=list(GATES), class_names=list(CLASS_NAMES),
                  selection="Direct dev hits, hard hits, fewer breaks; same tie-break for margin gate. "
                            "Common loss by summed direct dev quality over K. K and mode by dev quality only.",
                  device=torch.cuda.get_device_name(), torch_version=str(torch.__version__),
                  features_sha256=sha256(run / "features.json"))
    write_json(run / "training_config.json", config)
    records = {mode: [train_one(run, k, mode, train, dev) for k in KS] for mode in LOSSES}

    def objective_quality(mode):
        return tuple(map(sum, zip(*(quality(row["direct"]) for row in records[mode]), strict=True)))

    selected = max(LOSSES, key=objective_quality)
    heads = records[selected]
    _, k, method = max((quality(row[mode]), -row["k"], mode) for row in heads for mode in ("direct", "gated"))
    lock = dict(objective=selected, heads=heads, recommended_k=-k, recommended_method=method,
                config_sha256=sha256(run / "training_config.json"), baseline=START_SHA)
    write_json(run / "lock.json", lock)
    finalize(run)


def finalize(run):
    lock = read_json(run / "lock.json")
    heads, selected = lock["heads"], lock["objective"]
    train, dev = [torch.load(run / name, weights_only=True) for name in ("oof.pt", "dev.pt")]
    operating = {row["k"]: active_gate(row) for row in heads}
    write_json(run / "active_gates.json", dict(selection_sha256=sha256(run / "lock.json"), gates=operating))
    results = {}
    for row in heads:
        folder = run / f"top{row['k']}" / selected
        head = load_head(folder)
        results[row["k"]] = {}
        for name, data in [("oof_fit", train), ("dev", dev)]:
            scores = torch.cat([head(z.cuda(), f.cuda()).cpu() for z, f in
                                zip(data["z"].split(4096), data["f"].split(4096), strict=True)])
            results[row["k"]][name] = log_evaluation(folder, name, data, scores, operating[row["k"]]["cutoff"])
        if results[row["k"]]["dev"]["all"]["gated"]["correct"] != operating[row["k"]]["correct"]:
            raise ValueError("Active gate replay mismatch")
    write_json(run / "development.json", results)
    print("Locked", selected, "active gate comparison", operating, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(6)
    train_all(args.run)
