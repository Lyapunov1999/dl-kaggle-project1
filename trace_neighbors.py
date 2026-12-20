"""Post-hoc audit: where in a frozen Airbench do training neighbors favor a rival?"""

import argparse
import base64
from collections import Counter
import io
import json
from pathlib import Path

from PIL import Image
import torch
from torch.nn import functional as F
from torchvision.transforms.functional import pil_to_tensor

from audit_generalization import load_series
from experiment import write_json
from frozen_hard import LOCKED, REVIEWERS
from mine_recent import read_source
from replay_transfer import indexed
from score_airbench import predict_logits
from train_accuracy import read_json, sha256


def neighborhood(bank, queries, labels, truth, rival, k=20):
    """Unrestricted retrieval. Labels only enter the counts after the search."""
    if len(bank) != len(labels) or len(queries) != len(truth) or len(truth) != len(rival):
        raise ValueError("Unaligned feature bank")
    center = bank.mean(0)
    vec = F.normalize(bank - center).T.contiguous()
    indices = torch.cat([(F.normalize(z - center) @ vec).topk(k, dim=1).indices for z in queries.split(64)])
    near = labels[indices]
    return torch.stack([(near == y[:, None]).sum(1) for y in (truth, rival)], dim=1)


def describe(v, mask):
    correct, other = v[mask].T
    return dict(count=len(correct), no_true=int((correct == 0).sum()),
                more_true=int((correct > other).sum()), more_rival=int((other > correct).sum()),
                true_majority=int((correct > 10).sum()), rival_majority=int((other > 10).sum()),
                rival_only=int((other == 20).sum()), true_neighbors=int(correct.sum()),
                rival_neighbors=int(other.sum()))


def representations(net, cfg, images):
    from train_airbench import normalized

    parts = {name: [] for name in ("block1", "block2", "block3", "preclassifier")}
    for x in images.split(128):
        z = normalized(x, cfg["mean"], cfg["std"])
        for i, layer in enumerate(net):
            z = layer(z)
            if i in (2, 3, 4):
                v = z.float()
                desc = torch.cat((v.mean((2, 3)), .25 * v.amax((2, 3))), 1)
                parts[f"block{i-1}"].append(desc.cpu())
            if i == 6:
                parts["preclassifier"].append(z.float().cpu())
                break
    return {key: torch.cat(part) for key, part in parts.items()}


def pictures(path, ids, truth):
    html = path.read_text(encoding="utf-8")
    source = json.JSONDecoder().raw_decode(html.split("const groups=", 1)[1])[0][0]
    rows = {r["id"]: r for r in source["items"]}
    if set(rows) != set(ids) or [rows[i]["label"] for i in ids] != truth.tolist():
        raise ValueError("Review gallery is not aligned")
    x = []
    for i in ids:
        with Image.open(io.BytesIO(base64.b64decode(rows[i]["png"]))) as img:
            if img.mode != "RGB" or img.size != (32, 32):
                raise ValueError("Unexpected image")
            x.append(pil_to_tensor(img))
    return torch.stack(x)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="U with transfer_33 audit")
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(5)
    torch.backends.cudnn.benchmark_limit = 2
    source = args.archive.parent.parent
    audit = read_json(args.archive / "transfer_33/diagnosis.json")
    prior = indexed(args.archive / "official_hard_29.csv")
    ids = [row["id"] for row in audit]
    truth = torch.tensor([row["truth"] for row in audit])
    if len(ids) != LOCKED["official"][0] or len(set(ids)) != len(ids) or any(
            int(prior[i]["true_label"]) != int(t) for i, t in zip(ids, truth, strict=True)):
        raise ValueError("Historical target mismatch")
    # Choose a fixed rival even on pictures later classified correctly. A wrong
    # label always gets at least one vote because of the five-reviewer definition.
    alt = []
    for i, t in zip(ids, truth.tolist(), strict=True):
        votes = Counter(int(prior[i][key]) for key in REVIEWERS)
        votes.pop(t, None)
        alt.append(min(votes, key=lambda k: (-votes[k], k)))
    rival = torch.tensor(alt)
    x = pictures(source / "review.html", ids, truth)
    (train, labels), _, _, _ = read_source()
    digest = sha256(source / "split.json")
    missed = torch.tensor([r["missed"] for r in audit])
    agree = torch.tensor([r["votes"] == 33 for r in audit])
    groups = dict(all_386=torch.ones_like(missed), missed_33=missed,
                  unanimous_missed=missed & agree, other_hard=~missed)
    out = dict(scope="Diagnostics only. Fixed 386; old 33 misses are a subgroup. Not a classifier.",
               rival="most frequent wrong class among five original reviewers; ties use smaller ID",
               descriptor="single view; mean and 0.25*max concatenated per block; actual max for preclassifier",
               train_count=len(labels), k=20, split_sha256=digest,
               gallery_sha256=sha256(source / "review.html"), checkpoints={})
    cases = [dict(id=i, truth=t, rival=r) for i, t, r in zip(ids, truth.tolist(), alt, strict=True)]
    for folder in args.checkpoints:
        state = read_json(folder / "training_scores.json")["checkpoint_sha256"]
        if state != sha256(folder / "96-small/final.pt") or sha256(folder / "split.json") != digest:
            raise ValueError("Checkpoint / split changed")
        net, cfg = load_series(folder, "96-small", digest)
        pred = predict_logits(net, x, cfg).argmax(1)
        saved = folder / "independent/official_hard.csv"
        if saved.exists():
            table = indexed(saved)
            if set(ids) != set(table) or pred.tolist() != [int(table[i]["trial"]) for i in ids]:
                raise ValueError("Did not reproduce independent predictions")
        bank, queries = representations(net, cfg, train), representations(net, cfg, x)
        evidence = {key: neighborhood(v, queries[key], labels, truth, rival) for key, v in bank.items()}
        model = {}
        for name, mask in groups.items():
            votes = {key: describe(v, mask) for key, v in evidence.items()}
            first = evidence["block2"][mask]
            last = evidence["preclassifier"][mask]
            better, worse = first[:, 0] > first[:, 1], last[:, 0] < last[:, 1]
            model[name] = dict(blocks=votes, correct=int((pred[mask] == truth[mask]).sum()),
                               true_lead_block2_to_rival_lead_head=int((better & worse).sum()),
                               rival_lead_block2_to_true_lead_head=int(((first[:, 0] < first[:, 1]) &
                                                                       (last[:, 0] > last[:, 1])).sum()))
        out["checkpoints"][folder.name] = dict(path=str(folder), sha256=state, groups=model)
        for j, row in enumerate(cases):
            row[folder.name] = dict(prediction=int(pred[j]), counts_true_then_rival={
                name: v[j].tolist() for name, v in evidence.items()})
        print(folder, model["missed_33"], flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "summary.json", out)
    write_json(args.output / "examples.json", cases)


if __name__ == "__main__":
    main()
