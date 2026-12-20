"""Check the predictive value of two development metrics, without optimizing on external scores."""

import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from audit_generalization import load_series
from experiment import write_json
from frozen_hard import LOCKED
from mine_recent import read_source
from score_airbench import predict_logits
from train_accuracy import read_json, sha256


def associations(rows):
    """Include leave-one-model-out sensitivity since these checkpoints are correlated."""
    scores = np.array([[row[k] for k in ("dev", "dev_hard", "official_hard")] for row in rows.values()])
    result = {}
    for j, key in enumerate(("dev", "dev_hard")):
        def correlation(x):
            return float(spearmanr(x[:, j], x[:, 2]).statistic)

        loo = [correlation(np.delete(scores, i, axis=0)) for i in range(len(scores))]
        result[key] = {"spearman": correlation(scores), "leave_one_out_range": [min(loo), max(loo)]}
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="competition_18.json with A-J paths")
    parser.add_argument("--run", type=Path, required=True, help="Locked dual selection experiment")
    args = parser.parse_args()
    run = args.run
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark_limit = 3
    panel = read_json(run / "panel.json")
    digest = sha256(run / "split.json")
    if sha256(run / "panel.json") != read_json(run / "lock.json")["panel_sha256"]:
        raise ValueError("Selection record changed")
    _, (vx, vy), split, _ = read_source()
    if split != read_json(run / "split.json") or panel["val_ids"] != split["val_ids"]:
        raise ValueError("Validation split mismatch")
    mask = (torch.tensor(list(panel["predictions"].values())) != vy).sum(0) >= 2
    if torch.tensor(panel["val_ids"])[mask].tolist() != panel["hard_ids"] or int(mask.sum()) != 120:
        raise ValueError("Changed panel")
    roots = read_json(args.archive)["runs"]
    if set(roots) != set("ABCDEFGHIJ"):
        raise ValueError("Use the ten pre-existing student models A through J")
    results = {}
    for key, folder in roots.items():
        root = Path(folder)
        fit = read_json(root / "training_scores.json")
        fingerprint = sha256(root / "96-small/final.pt")
        if fit["checkpoint_sha256"] != fingerprint or sha256(root / "split.json") != digest:
            raise ValueError(f"Unexpected model {root}")
        net, cfg = load_series(root, "96-small", digest)
        hits = predict_logits(net, vx, cfg).argmax(1) == vy
        if int(hits.sum()) != fit["validation"]["correct"]:
            raise ValueError(f"Development score mismatch {key}")
        results[key] = dict(sha256=fingerprint, dev=int(hits.sum()), dev_hard=int(hits[mask].sum()))
        del net
    for key, folder in roots.items():
        summary = read_json(Path(folder) / "independent/summary.json")
        if (summary["trial"]["sha256"] != results[key]["sha256"] or
                summary["official"]["hard_ids_sha256"] != LOCKED["official"][1]):
            raise ValueError("Official subset mismatch")
        results[key]["official_hard"] = summary["official"]["models"]["trial"]["hard"]["correct"]
    report = {"counts": {"dev": len(vy), "dev_hard": int(mask.sum()), "official_hard": LOCKED["official"][0]},
              "historical_models": results, "associations": associations(results),
              "scope": "Diagnostic only. Shared data and few models; no test-based model selection."}
    write_json(run / "transfer.json", report)
    print(report["associations"])


if __name__ == "__main__":
    main()
