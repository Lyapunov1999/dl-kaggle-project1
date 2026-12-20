"""Matched from-scratch 96-small runs, with a new whole-cluster split."""
import argparse
from pathlib import Path

import torch

from accuracy_data import load_data
from context_audit import training_weights
from experiment import make_run_dir, write_json
from score_distribution import replay
from train_accuracy import read_json, sha256, training_normalization
from train_distribution import cluster_split, replay_indices
from train_hard import train_one


def prepare(run, old, train, val):
    ids = torch.tensor(old["train_ids"] + old["val_ids"])
    x, y = (torch.cat(parts) for parts in zip(train, val, strict=True))
    _, _, split = cluster_split(x, y, ids, old, seed=7319)
    write_json(run / "split.json", split)


def restyle(images, donors, strength=.7):
    """Blend per-channel color statistics, retaining the replay image's spatial layout."""
    src, dst = images.float(), donors.float()
    std, mean = torch.std_mean(src, (2, 3), keepdim=True)
    donor_std, donor_mean = torch.std_mean(dst, (2, 3), keepdim=True)
    gain = (donor_std / std.clamp_min(1.)).clamp(.5, 2.)
    matched = (src - mean) * gain + donor_mean
    return torch.lerp(src, matched, strength).round().clamp(0, 255).byte()


def fit(run, arm, training, dev, split, weights, seed):
    from train_airbench import RECIPES, SMALL_WIDTHS

    folder = run / arm / "96-small"
    folder.mkdir(parents=True)
    x, y = training
    extra = replay_indices(y)
    draw = torch.cat((torch.arange(len(y)), extra))
    mean, std = training_normalization(x)
    hyp = RECIPES["96-small"].hyp
    opt = hyp["opt"]
    if y[draw].bincount().tolist() != [5120] * 10:
        raise ValueError("Unexpected training draw")
    replay_views = None
    ids = torch.tensor(split["train_ids"])
    if arm == "rare":
        from rare_context import load_deciles, make_replay
        bins = load_deciles(run, split["train_ids"], y)
        draws, replay_views = make_replay(y, bins, int(opt["train_epochs"]))
        if not (y[draws] == y[extra]).all():
            raise ValueError("Replay label changed")
        sampling = dict(epoch_extra_ids=ids[draws].tolist(), border_sha256=sha256(run / "weights.csv"),
                        per_class=620, atypical_per_class=310, donor_seed_base=9150, view_seed_base=19310)
    else:
        sampling = {"extra_ids": ids[extra].tolist()}
    write_json(folder / "sampling.json", sampling)
    cfg = dict(variant="96-small", seed=seed, parameters=4846648, widths=SMALL_WIDTHS,
               mean=mean, std=std, opt=opt, aug=hyp["aug"], altflip=True, tta=2, lr_peak=.1,
               steps=int(opt["train_epochs"]) * (len(draw) // opt["batch_size"]),
               split_sha256=sha256(run / "split.json"), sampling_sha256=sha256(folder / "sampling.json"),
               arm=arm, torch_version=str(torch.__version__), device=torch.cuda.get_device_name())
    images = x[draw]
    if arm == "weighted":
        import sklearn
        cfg["sklearn"] = sklearn.__version__
        cfg["weight_sha256"] = sha256(run / "weights.csv")
    if arm == "style":
        donors = torch.randperm(len(y), generator=torch.Generator().manual_seed(913))[:len(extra)]
        images[len(y):] = restyle(x[extra], x[donors])
        cfg["style"] = dict(strength=.7, seed=913, donor_ids=torch.tensor(split["train_ids"])[donors].tolist())
    write_json(folder / "config.json", cfg)
    print(arm, "starting", cfg["steps"], flush=True)
    model, logits = train_one((images, y[draw]), dev, cfg, folder / "metrics.csv",
                              weights=weights[draw], replay_views=replay_views)
    torch.save({"model": model.state_dict(), "config": cfg}, folder / "final.pt")
    torch.save(logits[-1], folder / "validation.pt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="Existing experiment directory with a control")
    arms = parser.add_mutually_exclusive_group()
    arms.add_argument("--style", action="store_true", help="Restyle only the extra views instead of weighting")
    arms.add_argument("--rare", action="store_true", help="Refresh atypical views every epoch on a weighted run")
    parser.add_argument("--seed", type=int, default=2026, help="Seed for both arms when creating a new run")
    args = parser.parse_args()
    if args.rare and not args.run:
        parser.error("--rare requires --run with previously computed training deciles")
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark_limit = 3
    run = args.run or make_run_dir(Path("runs/context"))
    print("Run:", run, flush=True)
    train, val, _, old = load_data(cache_path="outputs/accuracy_pixels.pt")
    if not args.run:
        prepare(run, old, train, val)
    split = read_json(run / "split.json")
    training, dev = replay(train, val, split, old)
    if not args.run:
        fit(run, "control", training, dev, split, torch.ones(len(training[1])), args.seed)
    control = read_json(run / "control/96-small/config.json")
    if control["split_sha256"] != sha256(run / "split.json"):
        raise ValueError("Split changed since control training")
    if args.style or args.rare:
        fit(run, "rare" if args.rare else "style", training, dev, split, torch.ones(len(training[1])), control["seed"])
        return
    weights = training_weights(run, training, split)
    fit(run, "weighted", training, dev, split, weights, control["seed"])


if __name__ == "__main__":
    main()
