"""After fitting only: did repeatedly showing related training examples transfer?"""

import argparse
import base64
from collections import Counter
import csv
from hashlib import sha256 as hash_bytes
import json
from pathlib import Path
from statistics import median

from experiment import write_json
from frozen_hard import HISTORY, LOCKED
from inspect_neighbors import NAMES
from train_accuracy import read_json, sha256


def indexed(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    table = {int(r["id"]): r for r in rows}
    if len(table) != len(rows):
        raise ValueError(f"Duplicate ID in {path}")
    return table


def check_schedule(near, shuffled, labels, misses):
    anchors = near["additional_ids"]
    if anchors != shuffled["additional_ids"] or not anchors:
        raise ValueError("Anchor schedule mismatch")
    priority = {i for i, m in misses.items() if m >= 2}
    if not priority.issubset(anchors[0]):
        raise ValueError("Missing training hard examples")
    changes = 0
    for ids, related, control in zip(anchors, near["donor_ids"], shuffled["donor_ids"], strict=True):
        if ids != anchors[0] or len(ids) != len(set(ids)) or Counter(related) != Counter(control):
            raise ValueError("Unmatched replay populations")
        for i, a, b in zip(ids, related, control, strict=True):
            if labels[i] != labels[a] or labels[i] != labels[b] or misses[a] or misses[b]:
                raise ValueError("Class change or unreliable donor")
            changes += a != b
    if set(anchors[0]).intersection(i for row in near["donor_ids"] for i in row):
        raise ValueError("Anchor leaked into the partner bank")
    return dict(epochs=len(anchors), per_epoch=len(anchors[0]), hard_each_epoch=len(priority),
                pairs=len(anchors) * len(anchors[0]), different_partners=changes)


def load_run(root, digest, ids, truth):
    cfg = read_json(root / "96-small/config.json")
    fit = read_json(root / "training_scores.json")
    result = read_json(root / "independent/summary.json")
    if (sha256(root / "split.json") != digest or cfg["split_sha256"] != digest
            or sha256(root / "96-small/final.pt") != fit["checkpoint_sha256"]
            or result["trial"]["sha256"] != fit["checkpoint_sha256"]
            or result["official"]["hard_ids_sha256"] != LOCKED["official"][1]
            or sha256(root / "exposure.csv") != cfg["exposure_sha256"]
            or sha256(root / "schedule.json") != cfg["schedule_sha256"]):
        raise ValueError(f"Changed run: {root}")
    exposure = indexed(root / "exposure.csv")
    review = indexed(root / "train_review.csv")
    if list(exposure) != ids:
        raise ValueError("Changed course training IDs")
    pred = indexed(root / "independent/official_hard.csv")
    if {i: int(row["true_label"]) for i, row in pred.items()} != truth:
        raise ValueError("Changed test cohort")
    answer = {i: int(row["trial"]) for i, row in pred.items()}
    if sum(answer[i] == t for i, t in truth.items()) != result["official"]["models"]["trial"]["hard"]["correct"]:
        raise ValueError("Wrong prediction archive")
    schedule = read_json(root / "schedule.json")
    counts = Counter(i for row in schedule["additional_ids"] for i in row)
    if not set(counts).issubset(exposure) or any(int(r["extra_views"]) != counts[i] for i, r in exposure.items()):
        raise ValueError("Unverified additional views")
    return cfg, exposure, review, answer, schedule


def layer_table(record, names):
    """Compact, purely descriptive counts from fixed feature banks."""
    t, r = NAMES[record["truth"]], NAMES[record["rival"]]
    parts = []
    for name, tag in names.items():
        counts = record[tag]["counts_true_then_rival"]
        cells = []
        for level in ("block1", "block2", "block3", "preclassifier"):
            a, b = counts[level]
            if not 0 <= a <= a+b <= 20:
                raise ValueError("Invalid neighbor counts")
            cells.append(f'<td>{a} : {b}<div class="bar" style="--a:{5*a}%;--ab:{5*(a+b)}%"></div></td>')
        parts.append(f'<tr><th>{name}</th>{"".join(cells)}</tr>')
    return (f'<table><caption>每层最相似的 20 张训练图中，<b class="pos">{t}（真类）</b> : '
            f'<b class="neg">{r}（旧模型常错类）</b>，灰色为其余类别</caption>'
            f'<thead><tr><th>模型</th><th>第一组</th><th>第二组</th><th>第三组</th>'
            f'<th>分类前</th></tr></thead><tbody>{"".join(parts)}</tbody></table>')


def show_album(path, source, cases, models, trace=None, names=None, latest=None):
    # Reuse the embedded thumbnails from the frozen gallery, never a live web resource.
    raw = (source / "review.html").read_text(encoding="utf-8").split("const groups=", 1)[1]
    group = json.JSONDecoder().raw_decode(raw)[0][0]
    pictures = {r["id"]: r for r in group["items"]}
    cards = []

    def tile(image, title, body):
        return (f'<figure><img alt="{title}" src="data:image/png;base64,{image}" loading="lazy">'
                f'<figcaption><b>{title}</b><br>{body}</figcaption></figure>')

    def priority(r):
        changed = bool(latest[r["id"]]["correct"]) if latest else any(r[k] == r["truth"] for k in models)
        return (not changed, -r["votes"], r["id"])

    for row in sorted(cases, key=priority):
        i, t = row["id"], row["truth"]
        pic = pictures[i]
        if pic["label"] != t:
            raise ValueError("Thumbnail mismatch")
        answers = " · ".join(f'{key} {NAMES[row[key]]}{" ✓" if row[key] == t else " ×"}' for key in models)
        if latest:
            result = latest[i]
            winners = "、".join(result["correct"])
            headline = f'答对：{winners}' if winners else f'{len(result["predictions"])} 份预测均错'
            answers += f'<br><b>{headline}</b>'
        shots = tile(pic["png"], f"测试 #{i} · {NAMES[t]}",
                     f'原 33 票最高：{NAMES[row["mode"]]} {row["votes"]} 票<br>{answers}')
        for support in row["support"]:
            j = support["id"]
            data = base64.b64encode((Path("train_images") / f"train_{j:05d}.png").read_bytes()).decode()
            detail = " · ".join(f'{name} +{support[name]["extra"]}' for name in models)
            outcome = " · ".join(name + (" ✓" if support[name]["hit"] else " ×")
                                 for name in models if support[name]["hit"] is not None)
            shots += tile(data, f"训练 #{j} · {NAMES[t]}", detail + "<br>" + (outcome or "未单列复核"))
        extra = layer_table(trace[i], names) if trace else ""
        cards.append(f'<article id="case-{i}"><h2>#{i}　原对照：前 20 张有 {row["true_in_20"]} 张同类'
                     f'，首张同类排第 {row["first_rank"]}</h2><section>{shots}</section>{extra}</article>')
    note = "V 相似配对，W 同类打乱配对。V、W 的次数只计作为主图，不计作为配图。" if "V" in models else ""
    if latest:
        n = sum(not latest[r["id"]]["correct"] for r in cases)
        note += f' X 为两层近邻训练，replay_balanced 为另一划分的均衡续训。新增权重合计纠正了 {len(cases)-n} 张，仍有 {n} 张全错。'
    page = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>从训练近邻到未见错题</title>
<style>body{{background:#f0f4f5;color:#203d47;font:16px/1.6 system-ui;margin:25px auto;padding:0 4%;max-width:1060px}}
article{{background:white;border-radius:12px;padding:15px;margin:16px 0;break-inside:avoid}}
h1{{font-size:25px}}h2{{font-size:17px;margin:0 0 12px}}section{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}}
figure{{margin:0}}img{{width:100%;max-width:190px;image-rendering:pixelated}}figcaption{{font-size:14px}}
figure:first-child,.neg{{color:#9b422c}}.pos{{color:#096453}}
table{{border-collapse:collapse;width:100%;font-size:14px;text-align:center;margin-top:16px;table-layout:fixed}}
caption{{text-align:left;border-top:1px solid #d0dbdf;padding:10px 0}}td,th{{padding:3px 5px}}
.bar{{height:6px;border-radius:2px;background:linear-gradient(to right,#098573 0 var(--a),#bd6040 var(--a) var(--ab),#dde4e6 var(--ab))}}
@media(max-width:720px){{section{{grid-template-columns:1fr 1fr}}table{{font-size:12px}}}}</style>
<h1>从训练近邻到未见错题 · {len(cases)} 张</h1>
<p>左侧是原来的 33 份预测全部出错的官方测试图；右侧是原对照模型在 45,000 张训练图中找到的三张最近同类。
排名在全部训练图中计算，同类筛选仅用于事后解释。测试编号为去重后的行号，不是竞赛 ID。</p>
<p>＋表示额外回放次数，✓ / × 是该图片的分类结果。M 为合并模型，U 为动态回放。{note}没有训练过左侧测试图。新答对的图片排在前面。</p>
<p>定位图片：<a href="#case-379">#379 鸟</a>　<a href="#case-7999">#7999 猫</a>　其他请用浏览器查找编号。</p>
{chr(10).join(cards)}</html>"""
    path.write_text(page, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="U, with 29 predictions")
    parser.add_argument("--pairs", nargs=2, type=Path, help="Matched V and shuffled W")
    parser.add_argument("--trace", type=Path, help="Optional post-hoc trace_neighbors.py output for M and V")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.archive.parent.parent
    prior = indexed(args.archive / "official_hard_29.csv")
    context = indexed(root / "support_swap/support.csv")
    neighbors = indexed(root / "neighbors_ef/neighbors.csv")
    truth = {i: int(r["true_label"]) for i, r in prior.items()}
    digest = hash_bytes(",".join(map(str, sorted(truth))).encode()).hexdigest()
    if ((len(truth), digest) != LOCKED["official"] or set(truth) != set(context)
            or set(truth) != set(neighbors)):
        raise ValueError("Expected the frozen 386 pictures")
    train = indexed(root / "fit_diagnosis.csv")
    split_hash = sha256(root / "split.json")
    lock = read_json(root / "baseline.json")
    if lock["diagnosis_sha256"] != sha256(root / "fit_diagnosis.csv") or split_hash != lock["split_sha256"]:
        raise ValueError("Training set changed")
    ids = read_json(root / "split.json")["train_ids"]
    labels = {i: int(r["true_label"]) for i, r in train.items()}
    misses = {i: int(r["oof_misses"]) for i, r in train.items()}
    paths = {"U": args.archive}
    summary = dict(scope="Post-hoc, no training or selection; old 33 misses are not a replacement benchmark")
    if args.pairs:
        paths.update(zip("VW", args.pairs, strict=True))
    runs = {k: load_run(p, split_hash, ids, truth) for k, p in paths.items()}
    if args.pairs:
        if [runs[k][0]["pairing"]["mode"] for k in "VW"] != ["near", "shuffled"]:
            raise ValueError("Wrong order of matched pair")
        summary["paired_replay"] = check_schedule(runs["V"][4], runs["W"][4], labels, misses)
    rows = []
    for i, t in truth.items():
        r, c, n = prior[i], context[i], neighbors[i]
        votes = [int(r[key]) for key in (*HISTORY, *"ABCDEFGHIJKLMNOPQRSTU")]
        if (int(c["label"]) != t or int(n["true_label"]) != t or votes.count(t) != int(r["correct_models"])
                or runs["U"][3][i] != int(r["U"])):
            raise ValueError("Mismatched historical records")
        votes += [int(c[f"context_{key}"]) for key in ("control", "weighted", "style", "rare")]
        mode = min(set(votes), key=lambda key: (-votes.count(key), key))
        row = dict(id=i, truth=t, mode=mode, votes=votes.count(mode), missed=t not in votes,
                   first_rank=int(n["first_true_rank"]), true_in_20=int(n["true_in_20"]),
                   same_error_20=int(n["plurality_12"]) == mode and int(n["plurality_in_20"]) == 20,
                   M=int(r["M"]), support=[])
        row.update({key: data[3][i] for key, data in runs.items()})
        for k in range(1, 4):
            j = int(n[f"same{k}_train_id"])
            if labels[j] != t:
                raise ValueError("Training neighbor class mismatch")
            s = dict(id=j, hard=misses[j] >= 2)
            for name, (_, exposure, review, _, _) in runs.items():
                if int(exposure[j]["label"]) != t or (s["hard"] and j not in review):
                    raise ValueError("Training review mismatch")
                s[name] = dict(extra=int(exposure[j]["extra_views"]), weight=float(exposure[j]["original_weight"]),
                               hit=int(review[j]["new_prediction"]) == t if j in review else None)
            row["support"].append(s)
        rows.append(row)
    cases = [r for r in rows if r["missed"]]
    others = [r for r in rows if not r["missed"]]
    pool = {s["id"]: s for r in cases for s in r["support"]}
    summary.update(total=len(rows), missed_33=len(cases), unanimous=sum(r["votes"] == 33 for r in cases),
                   unanimous_rival_in_all_20=sum(r["votes"] == 33 and r["same_error_20"] for r in cases),
                   distinct_support=len(pool), hard_support=sum(s["hard"] for s in pool.values()),
                   support_replayed={k: sum(s[k]["extra"] for s in pool.values()) for k in runs},
                   support_hard_hits={k: sum(s[k]["hit"] for s in pool.values() if s["hard"]) for k in runs})
    for key, sample in (("missed", cases), ("others", others)):
        summary[key] = dict(count=len(sample), no_same_in_20=sum(not r["true_in_20"] for r in sample),
                            median_first_same_rank=median(r["first_rank"] for r in sample),
                            nearest_is_hard=sum(r["support"][0]["hard"] for r in sample),
                            any_hard=sum(any(s["hard"] for s in r["support"]) for r in sample))
    for name in runs:
        summary[name] = dict(hard_hits=sum(r[name] == r["truth"] for r in rows),
                             newly_correct=[r["id"] for r in cases if r[name] == r["truth"]],
                             fixed_M=sum(r[name] == r["truth"] != r["M"] for r in rows),
                             lost_M=sum(r[name] != r["truth"] == r["M"] for r in rows))
    if args.pairs:
        summary["paired_replay"].update(
            only_V=sum(r["V"] == r["truth"] != r["W"] for r in rows),
            only_W=sum(r["W"] == r["truth"] != r["V"] for r in rows),
            still_missed_35=sum(r["truth"] not in (r["V"], r["W"]) for r in cases))
    trace, names = None, None
    if args.trace:
        if not args.pairs:
            parser.error("--trace requires --pairs")
        incumbent = Path(read_json(args.archive / "competition_29.json")["runs"]["M"])
        names = {"M": incumbent.name, "V": paths["V"].name}
        trace = {r["id"]: r for r in read_json(args.trace / "examples.json")}
        info = read_json(args.trace / "summary.json")
        if (info["split_sha256"] != split_hash or set(trace) != set(truth)
                or info["gallery_sha256"] != sha256(root / "review.html")):
            raise ValueError("Unrelated trace")
        for name, folder in (("M", incumbent), ("V", paths["V"])):
            if info["checkpoints"][folder.name]["sha256"] != sha256(folder / "96-small/final.pt"):
                raise ValueError("Mismatched layer audit checkpoint")
            for r in rows:
                record = trace[r["id"]]
                if record["truth"] != r["truth"] or record[names[name]]["prediction"] != r[name]:
                    raise ValueError(f"Incorrect trace for {name} on {r['id']}")
        summary["verified_layer_predictions"] = dict(M=len(rows), V=len(rows))
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "summary.json", summary)
    write_json(args.output / "diagnosis.json", rows)
    show_album(args.output / "cases.html", root, cases, list(runs), trace, names)
    print(summary)


if __name__ == "__main__":
    main()
