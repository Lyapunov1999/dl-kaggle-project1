"""Build restorable outer learners and independent inner error lists for iterative replay."""
import csv
from pathlib import Path

import torch

from experiment import make_run_dir, write_json
from mistake_pool import DIGEST, SPLIT, dataset, verify_oof
from train_accuracy import read_json, sha256, training_normalization
from train_hard import train_one


SOURCE = Path("runs/mistake_replay/20261220T010640Z_76d5e20f")
START = SOURCE / "replay"
START_SHA = "0389806ad2292ff9ea0aef6b3e52346168263a01e7ea7105b30a7310a474f0af"


def dev_panel(split, y):
    root = SPLIT.parent
    votes = []
    hashes = {}
    for rel, names in [("validation.csv", ["control", "weighted"]),
                       ("style/validation.csv", ["style"]), ("rare/validation.csv", ["rare"])]:
        with (root / rel).open(newline="") as f:
            rows = list(csv.DictReader(f))
        if [int(r["id"]) for r in rows] != split["val_ids"] or [int(r["label"]) for r in rows] != y.tolist():
            raise ValueError("Mismatched proxy validation IDs")
        hashes[rel] = sha256(root / rel)
        votes.extend([[int(r[k]) for r in rows] for k in names])
    hard = (torch.tensor(votes) != y).sum(0) >= 3
    if int(hard.sum()) != 108:
        raise ValueError("Unexpected proxy cohort")
    return dict(hard_ids=torch.tensor(split["val_ids"])[hard].tolist(), inputs=hashes)


def nested_predictions(folds, teacher, excluded):
    """For an outer A holdout, use B to label C and C to label B. Never use A."""
    keep = folds != excluded
    source = 3 - excluded - folds[keep]
    if ((source == excluded) | (source == folds[keep])).any():
        raise ValueError("Teacher saw the query or outer holdout")
    pred = teacher[source, torch.where(keep)[0]]
    if (pred < 0).any():
        raise ValueError("Missing inner predictions")
    return pred


def main():
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark_limit = 3
    run = make_run_dir(Path("runs/iterative_replay"))
    print("Run:", run, flush=True)
    (run / "split.json").write_bytes((SOURCE / "split.json").read_bytes())
    (x, y), (_, vy), split = dataset(run)
    prior, folds = verify_oof(SOURCE, y)
    if sha256(START / "96-small/final.pt") != START_SHA:
        raise ValueError("Unexpected starting checkpoint")
    write_json(run / "panel.json", dev_panel(split, vy))
    cfg = read_json(SOURCE / "baseline/96-small/config.json")
    base = run / "initial"
    base.mkdir()
    outer = torch.full_like(y, -1)
    inner = torch.full((3, len(y)), -1, dtype=torch.long)
    fingerprints = {}
    for mode, epochs in (("outer", 18), ("inner", 12)):
        for k in range(3):
            fit = folds != k if mode == "outer" else folds == k
            mean, std = training_normalization(x[fit])
            opt = dict(cfg["opt"], train_epochs=epochs)
            seed = (2026 if mode == "outer" else 7740) + k
            config = dict(cfg, seed=seed, opt=opt, mean=mean, std=std, steps=epochs * (int(fit.sum()) // 1024),
                          arm=mode, fold=k, split_sha256=DIGEST)
            config.pop("sampling_sha256")
            name = f"{mode}{k}"
            print(name, "fit", int(fit.sum()), "predict", int((~fit).sum()), flush=True)
            model, scores = train_one((x[fit], y[fit]), (x[~fit], y[~fit]), config,
                                      base / f"{name}.csv", weights=torch.ones(int(fit.sum())))
            if mode == "outer":
                outer[~fit] = scores[-1].argmax(1)
                folder = base / name / "96-small"
                folder.mkdir(parents=True)
                write_json(folder / "config.json", config)
                torch.save(dict(config=config, model=model.state_dict()), folder / "final.pt")
                fingerprints[name] = sha256(folder / "final.pt")
            else:
                inner[k, ~fit] = scores[-1].argmax(1)
            del model
    if (outer < 0).any():
        raise ValueError("Incomplete OOF")
    torch.save(dict(folds=folds, before=outer, inner=inner), base / "pool.pt")
    record = dict(start=START_SHA, panel=sha256(run / "panel.json"), split=DIGEST, shadows=fingerprints,
                  pool=sha256(base / "pool.pt"), previous_errors=int((prior != y).sum()),
                  rebuilt_errors=int((outer != y).sum()), changed=int((outer != prior).sum()),
                  fixed=int(((outer == y) & (prior != y)).sum()), broken=int(((outer != y) & (prior == y)).sum()))
    write_json(run / "initial.json", record)
    print(record, flush=True)


if __name__ == "__main__":
    main()
