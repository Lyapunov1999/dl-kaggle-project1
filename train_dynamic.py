"""From scratch, refresh hard-example replay on the original locked 45k split."""

import argparse
import csv
from pathlib import Path

import torch

from experiment import make_run_dir, write_json
from mine_recent import RECENT, read_source
from rare_context import make_replay
from refine_hard import cohorts, score_training
from train_accuracy import read_json, sha256, training_normalization
from train_hard import balance_weights, train_one


def difficulty_bins(y, records):
    # Highest priority for repeatedly missed images; resolve ties using the
    # teacher's last true-vs-rival margin, not an independent test score.
    misses = torch.tensor([int(r["wrong_count"]) for r in records])
    margins = torch.tensor([float(r["last_margin"]) for r in records])
    if len(misses) != len(y) or not torch.isfinite(margins).all():
        raise ValueError("Invalid difficulty record")
    bins = torch.empty_like(y)
    for label in y.unique():
        idx = torch.where(y == label)[0]
        by_margin = idx[margins[idx].argsort(stable=True)]
        order = by_margin[misses[by_margin].argsort(descending=True, stable=True)]
        bins[order] = torch.arange(len(idx)) * 10 // len(idx)
    return bins


def main():
    from train_airbench import build_net, normalized

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--pair", choices=("near", "shuffled"), help="Mix same-class training pairs")
    args = parser.parse_args()
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark_limit = 3
    run = make_run_dir(args.run / (f"paired_{args.pair}" if args.pair else "dynamic"))
    print("Run:", run, flush=True)
    (x, y), dev, split, records = read_source()
    write_json(run / "split.json", split)
    cfg = read_json(RECENT["control"] / "96-small/config.json")
    diagnosis = args.run / "fit_diagnosis.csv"
    lock = read_json(args.run / "baseline.json")
    if (sha256(run / "split.json") != cfg["split_sha256"] or lock["split_sha256"] != cfg["split_sha256"]
            or sha256(diagnosis) != lock["diagnosis_sha256"]):
        raise ValueError("Frozen source changed")
    with diagnosis.open(newline="") as f:
        review_rows = list(csv.DictReader(f))
    ids = torch.tensor(split["train_ids"])
    if ([int(r["id"]) for r in review_rows] != ids.tolist() or
            [int(r["true_label"]) for r in review_rows] != y.tolist()):
        raise ValueError("Row mapping differs")
    groups = cohorts(review_rows)
    hard = groups["training_hard"]
    bins = difficulty_bins(y, records)
    if int(hard.sum()) != 3137 or (bins[hard] >= 2).any():
        raise ValueError("All fixed training hard cases must be in the priority stratum")
    epochs = int(cfg["opt"]["train_epochs"])
    if args.pair:
        from paired_replay import build_replay
        draws, donors, pair_meta, refresh = build_replay(x, y, records, lock, epochs, args.pair)
        if not torch.isin(torch.where(hard)[0], draws[0]).all():
            raise ValueError("Missing hard training anchor")
        print("Pair statistics:", pair_meta, flush=True)
    else:
        draws, refresh = make_replay(y, bins, epochs)
    # The augmented pixels change on every epoch. Slot labels must not change.
    slots = draws[0]
    if not torch.all(y[draws] == y[slots]) or y[slots].bincount().tolist() != [620] * 10:
        raise ValueError("Replay labels changed")
    draw = torch.cat((torch.arange(len(y)), slots))
    if cfg["steps"] != epochs * (len(draw) // cfg["opt"]["batch_size"]):
        raise ValueError("Unexpected training budget")
    mean, std = training_normalization(x)
    if (mean, std) != (cfg["mean"], cfg["std"]):
        raise ValueError("Training normalization drift")
    # Each extra view contributes one unit. Only original hard rows receive
    # the explicit extra coefficient; normalize their class mass separately.
    base_weight = balance_weights(1 + .35 * hard.float(), y, torch.arange(len(y)))
    weights = torch.cat((base_weight, torch.ones(len(slots))))
    frequency = draws.flatten().bincount(minlength=len(y))
    with (run / "exposure.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "label", "hard", "priority_decile", "original_weight", "extra_views"])
        writer.writerows(zip(ids.tolist(), y.tolist(), hard.int().tolist(), bins.tolist(),
                             base_weight.tolist(), frequency.tolist(), strict=True))
    for i, row in enumerate(review_rows):
        row.update(weight=float(base_weight[i]), extra_views=int(frequency[i]))
    schedule = {"additional_ids": ids[draws].tolist()}
    if args.pair:
        schedule["donor_ids"] = ids[donors].tolist()
    write_json(run / "schedule.json", schedule)
    cfg.update(replay="OOF-priority refresh", priority_per_class=310, rest_per_class=310,
               original_hard_factor=1.35, original_class_mass=4500, extra_class_mass=620,
               replay_seed=6449, donor_seed_base=9150, view_seed_base=19310,
               oof_sha256=lock["cohort_sha256"], schedule_sha256=sha256(run / "schedule.json"),
               exposure_sha256=sha256(run / "exposure.csv"), torch_version=str(torch.__version__),
               device=torch.cuda.get_device_name(), train_one_sha256=sha256(Path("train_hard.py")),
               replay_code_sha256=sha256(Path("rare_context.py")))
    if args.pair:
        for key in ("priority_per_class", "rest_per_class", "donor_seed_base"):
            del cfg[key]
        cfg.update(replay="same-class hard pairs", anchors_per_class=620, pairing=pair_meta,
                   pairing_code_sha256=sha256(Path("paired_replay.py")))
    folder = run / "96-small"
    folder.mkdir()
    write_json(folder / "config.json", cfg)
    print("Mean extra views, hard vs remaining:", float(frequency[hard].float().mean()),
          float(frequency[~hard].float().mean()), flush=True)
    net, val = train_one((x[draw], y[draw]), dev, cfg, folder / "metrics.csv", weights=weights, replay_views=refresh)
    torch.save({"model": net.state_dict(), "config": cfg, "epoch": epochs}, folder / "final.pt")
    from frozen_hard import metric
    curve = [dict(epoch=epochs, validation=metric(val[-1].argmax(1) == dev[1]))]
    score_training(run, build_net("96-small"), x, y, cfg, groups, normalized(x, mean, std),
                   review_rows, torch.stack(list(groups.values())).any(0), curve)


if __name__ == "__main__":
    main()
