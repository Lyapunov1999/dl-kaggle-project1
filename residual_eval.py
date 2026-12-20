"""Lock shared scales on development only, then replay every arm on untouched inputs."""
import argparse
import csv
from pathlib import Path
from statistics import median

import torch

from accuracy_data import load_data
from candidate_features import forward, frozen, unchanged, snapshot
from experiment import write_json
from frozen_hard import DEFAULT_AUDIT, LOCKED, read_frozen
from hard_specialist import official_data
from refresh_folds import SOURCE, START, START_SHA
from residual_metrics import summarize, uncertainty
from residual_train import ARMS, CACHE, MANIFEST_SHA, Residual, SCALES, SEEDS, evidence
from score_distribution import check_split
from train_accuracy import read_json, sha256


def select_scale(base, runs, labels, hard):
    reference = base.argmax(1) == labels
    grid = []
    for value in SCALES:
        correct = torch.stack([(z + value * delta).argmax(1) == labels for z, delta in runs])
        net = correct.int() - reference.int()
        grid.append(dict(scale=value, hard=int(net[:, hard].sum()), ordinary=int(net[:, ~hard].sum()),
                         all=int(net.sum()), by_seed=net.sum(1).tolist()))
    def priority(item):
        if item["ordinary"] >= 0:
            return 1, item["hard"], item["all"], -item["scale"]
        return 0, item["ordinary"], item["hard"], -item["scale"]
    best = max(grid, key=priority)
    return dict(scale=best["scale"], passes_ordinary=best["ordinary"] >= 0, grid=grid)


def fixed_inputs():
    if sha256(CACHE / "features.json") != MANIFEST_SHA:
        raise ValueError("OOF provenance changed")
    meta = read_json(CACHE / "features.json")
    if any(sha256(CACHE / p) != meta["hashes"][p] for p in ("bank.pt", "dev.pt")):
        raise ValueError("Bank or development cache changed")
    return torch.load(CACHE / "dev.pt", weights_only=True), torch.load(CACHE / "bank.pt", weights_only=True)


def lock(run):
    cfg = read_json(run / "config.json")
    if cfg["parent"] != START_SHA or cfg["seeds"] != list(SEEDS) or cfg["scales"] != list(SCALES):
        raise ValueError("Experiment settings changed")
    dev, _ = fixed_inputs()
    records, selection = {}, {}
    for arm in ARMS:
        runs = []
        for seed in SEEDS:
            key = f"{arm}_{seed}"
            folder = run / key
            info = read_json(folder / "config.json")
            if (sha256(folder / "model.pt") != info["sha256"] or info["parent"] != START_SHA
                    or sha256(folder / "dev.pt") != info["dev_sha256"] or info["seed"] != seed
                    or info["arm"] != arm or not info["bn_buffers_unchanged"]):
                raise ValueError("Run or checkpoint changed")
            data = torch.load(folder / "dev.pt", weights_only=True)
            if arm == "A" and not torch.equal(data["z"], dev["z"]):
                raise ValueError("A did not use the frozen reference")
            records[key] = info
            runs.append((data["z"], data["delta"]))
        if arm != "FT":
            selection[arm] = select_scale(dev["z"], runs, dev["y"], dev["hard"])
    if len({v["steps"] for v in records.values()}) != 1:
        raise ValueError("Different training budgets")
    if (run / "lock.json").exists():
        raise FileExistsError("Scale selection is already locked")
    write_json(run / "lock.json", dict(config_sha256=sha256(run / "config.json"), models=records, selection=selection))
    print("Development lock:", selection, flush=True)


def load_models(run, locked, seed):
    net, cfg = frozen(START, START_SHA)
    models = {"baseline": (net, None, 0.)}
    for arm in ARMS:
        key = f"{arm}_{seed}"
        path = run / key / "model.pt"
        if sha256(path) != locked["models"][key]["sha256"]:
            raise ValueError("Checkpoint changed after selection")
        state = torch.load(path, map_location="cpu", weights_only=True)
        if (state["arm"], state["seed"], state["parent"]) != (arm, seed, START_SHA):
            raise ValueError("Unexpected checkpoint")
        base = net
        if arm != "A":
            base, _ = frozen(START, START_SHA)
            base.load_state_dict(state["backbone"])
            if any(not torch.equal(b, dict(net.named_buffers())[k]) for k, b in base.named_buffers()):
                raise ValueError("BN running buffers changed")
        head, scale = None, 0.
        if arm != "FT":
            head = Residual().cuda().eval().requires_grad_(False)
            head.load_state_dict(state["head"])
            scale = locked["selection"][arm]["scale"]
        models[arm] = base, head, scale
    return models, cfg


def apply_head(head, scale, z, f):
    return z + scale * head(z, evidence(z, f[:, :, 9:]))


@torch.inference_mode()
def predict(model, cfg, bank, x):
    """Classify a batch. Only pixels and locked inference state are needed."""
    from train_airbench import normalized

    net, head, scale = model
    pixels = normalized(x, cfg["mean"], cfg["std"])
    if head is None:
        return forward(net, pixels).argmax(1)
    z, f, _ = forward(net, pixels, bank)
    return apply_head(head, scale, z, f).argmax(1)


@torch.inference_mode()
def scores(models, cfg, bank, images):
    from train_airbench import normalized

    parts = {name: [] for name in ("baseline", "FT", "A", "B", "B0")}
    for x in images.split(2000):
        pixels = normalized(x, cfg["mean"], cfg["std"])
        z, f, _ = forward(models["baseline"][0], pixels, bank)
        parts["baseline"].append(z.cpu())
        parts["A"].append(apply_head(*models["A"][1:], z, f).cpu())
        parts["FT"].append(forward(models["FT"][0], pixels).cpu())
        raw, feat, _ = forward(models["B"][0], pixels, bank)
        parts["B0"].append(raw.cpu())
        parts["B"].append(apply_head(*models["B"][1:], raw, feat).cpu())
    return {name: torch.cat(values) for name, values in parts.items()}


@torch.inference_mode()
def benchmark(models, cfg, bank, x, seed):
    x = x[:512].cuda()
    values = {k: [] for k in models}
    rng = torch.Generator().manual_seed(seed)
    for iteration in range(25):
        for index in torch.randperm(len(models), generator=rng):
            name = list(models)[int(index)]
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record()
            predict(models[name], cfg, bank, x)
            end.record()
            end.synchronize()
            if iteration >= 5:
                values[name].append(begin.elapsed_time(end))
    return {k: dict(samples_ms=v, us_per_image=median(v)*1000/len(x),
                    overhead_pct=100*(median(v)/median(values["baseline"])-1)) for k, v in values.items()}


def report(run, split, ids, y, hard, all_scores):
    base = all_scores["baseline"][0]
    if not all(torch.equal(z, base) for z in all_scores["baseline"]):
        raise ValueError("Non-reproducible reference scores")
    columns = {"id": list(ids), "truth": y.tolist(), "hard": hard.int().tolist(),
               "baseline": base.argmax(1).tolist(),
               "base_rank": ((base.argsort(dim=1, descending=True, stable=True) == y[:, None]).long().argmax(1)+1).tolist()}
    for arm in ("FT", "A", "B", "B0"):
        for seed, z in zip(SEEDS, all_scores[arm], strict=True):
            columns[f"{arm}_{seed}"] = z.argmax(1).tolist()
    with (run / f"{split}.csv").open("w", newline="") as file:
        w = csv.writer(file)
        w.writerow(columns)
        w.writerows(zip(*columns.values(), strict=True))
    result = {}
    for name, mask in (("all", None), ("ordinary", ~hard), ("hard", hard)):
        groups = {"baseline": summarize(y, base, base, mask)}
        for arm in ("FT", "A", "B", "B0"):
            groups[arm] = {seed: summarize(y, base, z, mask) for seed, z in zip(SEEDS, all_scores[arm], strict=True)}
        groups["uncertainty"] = {arm: uncertainty(y, base, all_scores[arm], mask) for arm in ("FT", "A", "B", "B0")}
        for arm, ref in (("B", "A"), ("B", "FT"), ("B", "B0"), ("A", "FT")):
            groups["uncertainty"][f"{arm}-{ref}"] = uncertainty(y, all_scores[ref], all_scores[arm], mask)
        result[name] = groups
        print(split, name, groups["baseline"]["correct"],
              {a: [v["correct"] for v in groups[a].values()] for a in ("FT", "A", "B", "B0")}, flush=True)
    return result


def evaluate(run):
    locked = read_json(run / "lock.json")
    if sha256(run / "config.json") != locked["config_sha256"]:
        raise ValueError("Training config changed")
    dev, bank = fixed_inputs()
    bank = [(mu.cuda(), prototype.cuda()) for mu, prototype in bank]
    train, val, held, old = load_data(cache_path="outputs/accuracy_pixels.pt")
    split = read_json(SOURCE / "split.json")
    check_split(split, old)
    pool = torch.cat((train[0], val[0]))
    pos = {i: j for j, i in enumerate(old["train_ids"] + old["val_ids"])}
    vx = pool[[pos[i] for i in dev["ids"]]]
    x, y, source = official_data(train, val, held)
    inputs = {"development": (vx, dev["y"], dev["ids"]), "heldout": (*held, old["test_ids"]),
              "official": (x, y, list(range(len(y))))}
    raw = {name: {} for name in inputs}
    timing = {}
    for seed in SEEDS:
        models, cfg = load_models(run, locked, seed)
        state = snapshot(models["baseline"][0])
        timing[seed] = benchmark(models, cfg, bank, vx, seed)
        for name, (xx, _, _) in inputs.items():
            output = scores(models, cfg, bank, xx)
            if name == "development":
                for arm in ARMS:
                    stored = torch.load(run / f"{arm}_{seed}" / "dev.pt", weights_only=True)
                    expected = stored["z"] + models[arm][2] * stored["delta"]
                    if not torch.equal(output[arm].argmax(1), expected.argmax(1)):
                        raise ValueError(f"Dev replay failed for {arm} {seed}")
            for key, values in output.items():
                raw[name].setdefault(key, []).append(values)
        unchanged(models["baseline"][0], state)
        print("Predictions locked", seed, flush=True)
    write_json(run / "timing.json", timing)
    torch.save(raw, run / "all_scores.pt")
    results = {"selection_sha256": sha256(run / "lock.json"), "source": source, "hard_ids": LOCKED}
    for name, (_, yy, ids) in inputs.items():
        hard = dev["hard"] if name == "development" else read_frozen(DEFAULT_AUDIT / f"{name}.csv", ids, yy)[2]
        if name == "official":
            with (SOURCE / "hard386.csv").open(newline="") as f:
                old_pred = [int(r["replay"]) for r in csv.DictReader(f)]
            base = raw[name]["baseline"][0].argmax(1)
            if base[hard].tolist() != old_pred or int((base[hard] == yy[hard]).sum()) != 94:
                raise ValueError("Did not reproduce the historical baseline")
        results[name] = report(run, name, ids, yy, hard, raw[name])
    write_json(run / "results.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--lock", action="store_true", help="Choose lambda on development before test evaluation")
    args = parser.parse_args()
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark_limit = 3
    if args.lock:
        lock(args.run)
    else:
        evaluate(args.run)
