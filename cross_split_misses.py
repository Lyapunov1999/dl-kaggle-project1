"""Join locked top-1 predictions for diagnosis only, never for fitting or reranking."""

import argparse
from collections import Counter
from hashlib import sha256 as hash_bytes
from pathlib import Path

from experiment import write_json
from frozen_hard import HISTORY, LOCKED
from replay_transfer import indexed, show_album
from train_accuracy import read_json, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--combined", type=Path, required=True)
    parser.add_argument("--context", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--album", action="store_true", help="Annotate the original 100 cases using M, V and X traces")
    args = parser.parse_args()
    count = int(args.combined.stem.rsplit("_", 1)[1])
    folder = args.combined.parent
    prior = indexed(args.combined)
    cross = indexed(args.context / "support.csv")
    extra = indexed(args.replay / "hard386.csv")
    meta = read_json(args.replay / "hard386.json")
    primary = read_json(folder / "independent/summary.json")
    runs = read_json(folder / f"competition_{count}.json")["runs"]
    columns = [*HISTORY, *runs]
    digest = hash_bytes(",".join(map(str, sorted(prior))).encode()).hexdigest()
    if ((len(prior), digest) != LOCKED["official"] or len(columns) != count
            or not set(prior) == set(cross) == set(extra) or meta["hard_ids_sha256"] != digest
            or meta["source"]["retained_pixels_sha256"] != primary["official_source"]["retained_pixels_sha256"]):
        raise ValueError("Expected identical frozen cohort")
    for k, checkpoint in meta["checkpoints"].items():
        if (sha256(args.replay / k / "96-small/final.pt") != checkpoint
                or sum(r[k] == r["truth"] for r in extra.values()) != meta["scores"][k]["correct"]):
            raise ValueError("Alternate split replay does not match checkpoint or results")
    context_keys = ["context_" + k for k in ("control", "weighted", "style", "rare")]
    rows = []
    for i, row in prior.items():
        t = int(row["true_label"])
        votes = {k: int(row[k]) for k in columns}
        if (int(cross[i]["label"]) != t or int(extra[i]["truth"]) != t
                or list(votes.values()).count(t) != int(row["correct_models"])):
            raise ValueError(f"Inconsistent labels or predictions: {i}")
        votes.update({k: int(cross[i][k]) for k in context_keys})
        votes.update({"replay_" + k: int(extra[i][k]) for k in meta["checkpoints"]})
        hits = [k for k, pred in votes.items() if pred == t]
        rows.append(dict(id=i, truth=t, correct=hits, unanimous=len(set(votes.values())) == 1, predictions=votes))
    n = len(rows[0]["predictions"])
    failed = [row for row in rows if not row["correct"]]
    stats = dict(scope="Post-hoc top-1 comparison only; no voting, training or private scores",
                 cohort_sha256=digest, predictors=n, total=len(rows), all_wrong=len(failed),
                 unanimous_wrong=sum(row["unanimous"] for row in failed),
                 all_wrong_by_label=dict(Counter(r["truth"] for r in failed)),
                 single_rescues=[(r["id"], r["correct"][0]) for r in rows if len(r["correct"]) == 1],
                 sources={str(p): sha256(p) for p in (args.combined, args.context / "support.csv",
                                                      args.replay / "hard386.csv")})
    write_json(folder / f"cross_split_{n}.json", dict(stats, rows=sorted(rows, key=lambda r: (len(r["correct"]), r["id"]))))
    if args.album:
        latest = {r["id"]: r for r in rows}
        cases = [r for r in read_json(Path(runs["W"]) / "transfer_35/diagnosis.json") if r["missed"]]
        names = {key: Path(runs[key]).name for key in ("M", "V", "X")}
        trace = {r["id"]: r for r in read_json(Path(runs["V"]) / "layer_audit/examples.json")}
        for r in read_json(Path(runs["X"]) / "layer_audit/examples.json"):
            i = r["id"]
            if r["truth"] != trace[i]["truth"] or r["rival"] != trace[i]["rival"]:
                raise ValueError("Incompatible layer audits")
            trace[i][names["X"]] = r[names["X"]]
        if set(trace) != set(prior) or len(cases) != 100:
            raise ValueError("Original report changed")
        for i, r in trace.items():
            if r["truth"] != latest[i]["truth"] or any(
                    r[tag]["prediction"] != latest[i]["predictions"][key] for key, tag in names.items()):
                raise ValueError("Inconsistent trace or predictions")
        show_album(folder / f"cases_{n}.html", args.context.parent, cases, list("UVW"), trace, names, latest)
    print(stats)


if __name__ == "__main__":
    main()
