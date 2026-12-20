"""Compare locked final checkpoints and export separate, ID-verified predictions."""
import argparse
import csv
from pathlib import Path

import torch
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from accuracy_data import load_data
from audit_generalization import load_series, read_predictions
from compare_accuracy import paired_deltas
from context_audit import class_bins, features
from data import CLASS_NAMES
from experiment import write_json
from external_shift import independent_images
from frozen_hard import DEFAULT_AUDIT, read_frozen
from predict import TestImages, cifar_pixels, read_template, validate_image_ids
from score_airbench import accuracy, export_submission, predict_logits
from score_distribution import replay
from train_accuracy import read_json, sha256


def domain_shift(held, comp):
    """Diagnostic only: distinguish sources without any class labels."""
    z = features(torch.cat((held, comp))).numpy()
    source = torch.arange(len(z)).ge(len(held)).long().numpy()
    clf = ExtraTreesClassifier(n_estimators=192, min_samples_leaf=8, random_state=778, n_jobs=4)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=778)
    score = cross_val_predict(clf, z, source, cv=cv, method="predict_proba")[:, 1]
    rank = torch.from_numpy(score[:len(held)]).argsort(descending=True, stable=True)
    mask = torch.zeros(len(held), dtype=torch.bool)
    mask[rank[:len(held) // 5]] = True
    return float(roc_auc_score(source, score)), mask


def compare(y, bins, pred, candidate, hard=None, similar=None):
    groups = {"all": y >= 0, "bottom20": bins < 2, "top20": bins >= 8,
              "cat_dog_bird": (y == 3) | (y == 5) | (y == 2)}
    if hard is not None:
        groups["frozen_hard"] = hard
    if similar is not None:
        groups["competition_like"] = similar
    groups.update({name: y == k for k, name in enumerate(CLASS_NAMES)})
    paired = paired_deltas({"tta": pred["control"]}, {"tta": pred[candidate]}, y, groups)["tta"]
    for key, mask in groups.items():
        for arm, guess in pred.items():
            paired[key][arm] = accuracy((guess == y)[mask])
    return paired


def verify_configs(run, configs, labels):
    common = []
    ignored = {"arm", "weight_sha256", "sklearn", "style"}
    if "rare" in configs:
        from rare_context import load_deciles, schedule

        ids = read_json(run / "split.json")["train_ids"]
        bins = load_deciles(run, ids, labels)
        plan = read_json(run / "rare/96-small/sampling.json")
        draws = schedule(labels, bins, int(configs["rare"]["opt"]["train_epochs"]))
        if (plan["border_sha256"] != sha256(run / "weights.csv")
                or plan["epoch_extra_ids"] != torch.tensor(ids)[draws].tolist()):
            raise ValueError("Unexpected rare-scene schedule")
        # The rare arm has a fresh, independently checked draw for every epoch.
        ignored.add("sampling_sha256")
    for arm, cfg in configs.items():
        if cfg["arm"] != arm or cfg["sampling_sha256"] != sha256(run / arm / "96-small/sampling.json"):
            raise ValueError("Wrong model or training draw")
        common.append({k: v for k, v in cfg.items() if k not in ignored})
    if common[0] != common[1] or ("weighted" in configs and
                                  configs["weighted"]["weight_sha256"] != sha256(run / "weights.csv")):
        raise ValueError("Mismatched training settings or weighting file")
    if "style" in configs:
        style = configs["style"]["style"]
        train_ids = torch.tensor(read_json(run / "split.json")["train_ids"])
        order = torch.randperm(len(train_ids), generator=torch.Generator().manual_seed(style["seed"]))
        count = len(read_json(run / "style/96-small/sampling.json")["extra_ids"])
        if style["donor_ids"] != train_ids[order[:count]].tolist():
            raise ValueError("Unexpected replay donors")


@torch.inference_mode()
def score(run, audit, candidate, submission=None):
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark_limit = 3
    train, val, held, old = load_data(cache_path="outputs/accuracy_pixels.pt")
    split = read_json(run / "split.json")
    digest = sha256(run / "split.json")
    training, dev = replay(train, val, split, old)
    output = run if candidate == "weighted" else run / candidate
    configs = {arm: read_json(run / arm / "96-small/config.json") for arm in ("control", candidate)}
    verify_configs(run, configs, training[1])
    template = Path("sample_submission.csv")
    columns, rows = read_template(template)
    images = TestImages("test_images", transform=cifar_pixels)
    validate_image_ids(images, rows)
    positions = {key: i for i, key in enumerate(images.ids)}
    comp = torch.stack([images[positions[key]] for key, _ in rows])
    datasets = {"validation": (*dev, split["val_ids"]), "heldout": (*held, split["test_ids"])}
    auc, similar = domain_shift(held[0], comp)
    summary = dict(split_sha256=digest, border_domain_auc=auc, kaggle_private_accuracy=None,
                   val_clusters=len(set(split["val_clusters"])), submissions={})
    if audit:
        official_x, official_y, _, source, _ = independent_images(
            None, torch.cat((train[0], val[0], held[0])), comp, "cuda")
        frozen = read_json(audit / "summary.json")["official_source"]
        for field in ("sha256", "retained_indices_sha256", "retained_pixels_sha256", "competition_pixels_sha256"):
            if source[field] != frozen[field]:
                raise ValueError(f"Official data changed: {field}")
        summary["official_source"] = source
        datasets["official"] = (official_x, official_y, list(range(len(official_y))))
    # True labels are used for evaluation slices only. No model is selected on these scores.
    probe = ExtraTreesClassifier(n_estimators=128, min_samples_leaf=12, random_state=152, n_jobs=4)
    probe.fit(features(training[0]).numpy(), training[1].numpy())
    predictions = {key: {} for key in datasets}
    competition = {}
    for arm in configs:
        folder = run / arm
        model, cfg = load_series(folder, "96-small", digest)
        for name, (x, _, _) in datasets.items():
            pred = predict_logits(model, x, cfg).argmax(1)
            if name == "validation":
                saved = torch.load(folder / "96-small/validation.pt", weights_only=True)
                if not torch.equal(pred, saved.argmax(1)):
                    raise ValueError("Reloaded predictions differ from validation log")
            predictions[name][arm] = pred
        competition[arm] = predict_logits(model, comp, cfg).argmax(1)
        if arm == "control" and (folder / "submission.csv").exists():
            path = folder / "submission.csv"
            if not torch.equal(read_predictions(path, rows), competition[arm]):
                raise ValueError("Stored control submission differs from checkpoint")
            summary["submissions"][arm] = read_json(folder / "submission.csv.metadata.json")
            continue
        path = submission if submission and arm == candidate else folder / "submission.csv"
        info = export_submission(path, columns, rows, [key for key, _ in rows], competition[arm])
        if not torch.equal(read_predictions(path, rows), competition[arm]):
            raise ValueError("Submission round-trip failed")
        info.update(checkpoint_sha256=sha256(folder / "96-small/final.pt"), split_sha256=digest,
                    template_sha256=sha256(template), class_names=list(CLASS_NAMES), tta=2)
        write_json(path.with_suffix(".csv.metadata.json"), info)
        summary["submissions"][arm] = info
    summary["competition_changed"] = int((competition["control"] != competition[candidate]).sum())
    for name, (x, y, ids) in datasets.items():
        bins = class_bins(torch.from_numpy(probe.predict_proba(features(x).numpy())), y)
        hard = None if name == "validation" or not audit else read_frozen(audit / f"{name}.csv", ids, y)[2]
        result = compare(y, bins, predictions[name], candidate, hard, similar if name == "heldout" else None)
        summary[name] = result
        with (output / f"{name}.csv").open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["id", "label", "decile", "control", candidate, "frozen_hard", "competition_like"])
            writer.writerows(zip(ids, y.tolist(), bins.tolist(), predictions[name]["control"].tolist(),
                                 predictions[name][candidate].tolist(),
                                 hard.int().tolist() if hard is not None else [""] * len(y),
                                 similar.int().tolist() if name == "heldout" else [""] * len(y), strict=True))
        print(name, {k: result[k] for k in ("all", "bottom20", "frozen_hard") if k in result}, flush=True)
    write_json(output / "scores.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    arms = parser.add_mutually_exclusive_group()
    arms.add_argument("--style", action="store_true", help="Compare replay color transfer against the control")
    arms.add_argument("--rare", action="store_true", help="Score dynamic rare-scene replay")
    parser.add_argument("--submission", type=Path, help="New CSV path for candidate predictions")
    parser.add_argument("--audit", type=Path, nargs="?", const=DEFAULT_AUDIT,
                        help="Also evaluate the historical hard groups and deduplicated official test data")
    args = parser.parse_args()
    if args.submission and (args.submission.suffix != ".csv" or args.submission.exists()
                            or args.submission.with_suffix(".csv.metadata.json").exists()):
        parser.error("Choose an unused .csv path")
    score(args.run, args.audit, "rare" if args.rare else "style" if args.style else "weighted", args.submission)
