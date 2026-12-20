"""Post-lock tests of the same three heads and a paired CUDA latency benchmark."""
import argparse
import csv
from pathlib import Path
from statistics import median

import torch

from accuracy_data import load_data
from candidate_features import extract, forward, frozen, snapshot, unchanged
from candidate_heads import active_gate, candidates, load_head, log_evaluation, margin
from experiment import write_json
from frozen_hard import DEFAULT_AUDIT, LOCKED, read_frozen
from hard_specialist import official_data
from refresh_folds import SOURCE, START, START_SHA
from score_distribution import check_split
from train_accuracy import read_json, sha256


def load_locked(run):
    lock = read_json(run / "lock.json")
    active = read_json(run / "active_gates.json")
    cfg = read_json(run / "training_config.json")
    feat = read_json(run / "features.json")
    if (active["selection_sha256"] != sha256(run / "lock.json")
            or lock["baseline"] != START_SHA or lock["config_sha256"] != sha256(run / "training_config.json")
            or cfg["features_sha256"] != sha256(run / "features.json")
            or feat["hashes"]["bank.pt"] != sha256(run / "bank.pt")):
        raise ValueError("Experiment changed after selection")
    net, config = frozen(START, START_SHA)
    bank = torch.load(run / "bank.pt", weights_only=True, map_location="cuda")
    heads = {}
    for row in lock["heads"]:
        k = row["k"]
        path = run / f"top{k}" / lock["objective"]
        if sha256(path / "best.pt") != row["sha256"]:
            raise ValueError("Reranker changed")
        gate = active["gates"][str(k)]
        if gate != active_gate(row):
            raise ValueError("Operating point changed")
        heads[k] = load_head(path), gate["cutoff"]
    return lock, net, config, bank, heads


@torch.inference_mode()
def classify(net, cfg, bank, head, cutoff, images):
    """Deployment path on uint8 CUDA/CPU images; no labels, dataset IDs or cohort information."""
    from train_airbench import normalized

    pixels = normalized(images, cfg["mean"], cfg["std"])
    if head is None:
        return forward(net, pixels).argmax(1)
    z, f, _ = forward(net, pixels, bank)
    best = head(z, f).argmax(1)
    ids = candidates(z, head.k)
    chosen = ids.gather(1, best[:, None]).flatten()
    return chosen if cutoff is None else torch.where(margin(z) <= cutoff, chosen, ids[:, 0])


@torch.inference_mode()
def benchmark(net, cfg, bank, heads, images, repeats=30):
    """Input resident on GPU. Same six network passes, interleaved arms, synchronized CUDA events."""
    x = images[:512].cuda()
    cases = {"baseline": (None, None)}
    for k, (head, cutoff) in heads.items():
        cases[f"top{k}_direct"] = head, None
        cases[f"top{k}_gated"] = head, cutoff
    elapsed = {key: [] for key in cases}
    rng = torch.Generator().manual_seed(229)
    for i in range(repeats + 5):
        for key in torch.randperm(len(cases), generator=rng).tolist():
            label = list(cases)[key]
            head, cutoff = cases[label]
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            classify(net, cfg, bank, head, cutoff, x)
            end.record()
            end.synchronize()
            if i >= 5:
                elapsed[label].append(start.elapsed_time(end))
    baseline = median(elapsed["baseline"])
    rows = {}
    for key, samples in elapsed.items():
        t = median(samples)
        rows[key] = dict(batch_ms=t, us_per_image=t * 1000 / len(x), extra_us=(t - baseline) * 1000 / len(x),
                         overhead_pct=100 * (t / baseline - 1), samples_ms=samples)
    return dict(batch=len(x), device=torch.cuda.get_device_name(), warmup=5, repeats=repeats, timing=rows)


@torch.inference_mode()
def main(run):
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark_limit = 3
    lock, net, cfg, bank, heads = load_locked(run)
    state = snapshot(net)
    train, val, held, old = load_data(cache_path="outputs/accuracy_pixels.pt")
    check_split(read_json(SOURCE / "split.json"), old)
    timing = benchmark(net, cfg, bank, heads, held[0])
    write_json(run / "latency.json", timing)
    print("Batch medians", {n: round(t["batch_ms"], 3) for n, t in timing["timing"].items()}, flush=True)
    x, y, source = official_data(train, val, held)
    reports = dict(lock_sha256=sha256(run / "lock.json"), gates_sha256=sha256(run / "active_gates.json"),
                   source=source, frozen=START_SHA,
                   model_params=sum(p.numel() for p in net.parameters()))
    for name, xx, yy, ids in [("heldout", *held, old["test_ids"]), ("official", x, y, list(range(len(y))))]:
        z, f, _ = extract(net, cfg, bank, xx)
        # Compute every score before the evaluation-only subgroup is identified.
        scores = {k: head(z.cuda(), f.cuda()).cpu() for k, (head, _) in heads.items()}
        _, _, hard = read_frozen(DEFAULT_AUDIT / f"{name}.csv", ids, yy)
        if name == "official":
            with (SOURCE / "hard386.csv").open(newline="") as file:
                prior = list(csv.DictReader(file))
            if (torch.where(hard)[0].tolist() != [int(r["id"]) for r in prior]
                    or z[hard].argmax(1).tolist() != [int(r["replay"]) for r in prior]
                    or int((z[hard].argmax(1) == yy[hard]).sum()) != 94):
                raise ValueError("Baseline does not reproduce 94/386")
        data = dict(z=z, y=yy, ids=ids, hard=hard)
        reports[name] = dict(hard_ids_sha256=LOCKED[name][1], results={})
        torch.save(dict(logits=z, scores=scores, ids=ids), run / f"{name}_outputs.pt")
        for k, (_, cutoff) in heads.items():
            folder = run / f"top{k}" / lock["objective"]
            result = log_evaluation(folder, name, data, scores[k], cutoff)
            reports[name]["results"][k] = result
            print(name, k, {group: [row[method]["correct"] for method in ("baseline", "direct", "gated")]
                            for group, row in result.items()}, flush=True)
    unchanged(net, state)
    if sha256(START / "96-small/final.pt") != START_SHA:
        raise ValueError("Frozen checkpoint file changed")
    reports["frozen_state_checked"] = True
    write_json(run / "evaluation.json", reports)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    main(parser.parse_args().run)
