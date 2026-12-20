"""Read-only audit of fixed official CIFAR-10 errors. Not a training sampler.

Find the nearest course training images before consulting the true label; then
measure how far down the same ranking one must go to find the correct class.
All labels and IDs in these reports are for diagnosis only.
"""

import argparse
from collections import Counter
import csv
from pathlib import Path

import torch
from torch.nn import functional as F

from accuracy_data import load_data
from audit_generalization import load_series
from compare_accuracy import write_report
from data import CLASS_NAMES
from external_shift import independent_images
from frozen_hard import DEFAULT_AUDIT, HISTORY, LOCKED, read_frozen
from mine_recent import RECENT
from predict import TestImages, cifar_pixels, read_template, validate_image_ids
from recent_gallery import png
from score_distribution import replay
from train_accuracy import read_json, sha256


ROOT = Path("runs/recent_hard/20261219T222200Z_1319a2ef")
RUNS = (ROOT, ROOT / "invariance/20261219T222751Z_9e11a7ab",
        ROOT / "fresh/20261219T223403Z_c00bbdfa", ROOT / "sam/20261219T224712Z_48f78dd4")
NAMES = ("飞机", "汽车", "鸟", "猫", "鹿", "狗", "蛙", "马", "船", "卡车")


def predictions(labels, source):
    """Reconstruct the 12-way intersection; only eight models have full-split CSVs."""
    archive = DEFAULT_AUDIT / "official.csv"
    old, _, hard = read_frozen(archive, range(len(labels)), labels)
    ids = hard.nonzero().flatten().tolist()
    votes = torch.stack([old[name] for name in HISTORY], dim=1)
    extra, hashes = [], {}
    for name, root in zip("ABCD", RUNS, strict=True):
        summary = read_json(root / "independent/summary.json")
        if (summary["official"]["hard_ids_sha256"] != LOCKED["official"][1]
                or summary["official"]["audit_sha256"] != sha256(archive)
                or summary["official_source"]["retained_pixels_sha256"] != source["retained_pixels_sha256"]
                or summary["trial"]["sha256"] != sha256(root / "96-small/final.pt")):
            raise ValueError(f"Run or immutable cohort changed: {root}")
        path = root / "independent/official_hard.csv"
        with path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        if ([int(r["id"]) for r in rows] != ids
                or [int(r["true_label"]) for r in rows] != labels[hard].tolist()
                or [[int(r[k]) for k in HISTORY] for r in rows] != votes[hard].tolist()):
            raise ValueError(f"Historical row mismatch: {path}")
        extra.append(torch.tensor([int(r["trial"]) for r in rows]))
        hashes[name] = sha256(path)
    all_votes = torch.cat([votes[hard], torch.stack(extra, 1)], 1)
    missed = torch.zeros_like(hard)
    missed[hard] = (all_votes != labels[hard, None]).all(1)
    if len(labels) != 9846 or int(missed.sum()) != 126:
        raise ValueError("Unexpected deduplication or all-12 error cohort")
    return votes, all_votes, hard, missed, hashes


def nearest(bank, query, train_y, y):
    """Centered cosine, highest first. True-class rank uses competition ranking for ties."""
    center = bank.mean(0)
    gallery = F.normalize(bank - center).T.contiguous()
    train_y = train_y.to(bank.device)
    results = []
    for q, target in zip(query.split(256), y.split(256), strict=True):
        similarity = F.normalize(q - center) @ gallery
        values, indices = similarity.topk(20, 1)
        # This second, label-conditioned retrieval is illustrative, never predictive.
        same = train_y[None, :] == target.to(bank.device)[:, None]
        best, same_ids = similarity.masked_fill(~same, -torch.inf).topk(3, 1)
        rank = 1 + (similarity > best[:, :1]).sum(1)
        results.append((indices.cpu(), values.cpu(), same_ids.cpu(), best.cpu(), rank.cpu()))
    return tuple(torch.cat(parts) for parts in zip(*results, strict=True))


def describe(mask, y, neighbors, scores, true_scores, ranks, common):
    n = int(mask.sum())
    same = neighbors[mask] == y[mask, None]
    near_mode = neighbors[mask] == common[mask, None]
    return {
        "count": n, "nearest_true": int(same[:, 0].sum()),
        "nearest_true_rate": float(same[:, 0].double().mean()),
        "no_true_in_20": int((~same.any(1)).sum()),
        "true_fraction_in_20": float(same.double().mean()),
        "nearest_matches_plurality": int(near_mode[:, 0].sum()),
        "plurality_fraction_in_20": float(near_mode.double().mean()),
        "majority_of_neighbors_wrong": int((same.sum(1) < 10).sum()),
        "median_first_true_rank": float(ranks[mask].float().quantile(.5)),
        "median_nearest_cosine": float(scores[mask, 0].median()),
        "median_true_cosine": float(true_scores[mask, 0].median()),
        "median_cosine_gap": float((scores[mask, 0] - true_scores[mask, 0]).median()),
    }


def html_board(path, rows, x, train_x, train_ids, train_y):
    positions = {key: i for i, key in enumerate(train_ids)}

    def tile(image, label, ident, score=None):
        detail = "官方去重行" if score is None else f"训练 · {score:.3f}"
        return (f'<figure><img alt="{NAMES[label]} {ident}" loading="lazy" src="data:image/png;base64,{png(image)}">'
                f'<figcaption>{NAMES[label]} #{ident}<small>{detail}</small></figcaption></figure>')

    def matches(row, prefix):
        items = []
        for j in range(1, 4):
            key = row[f"{prefix}{j}_train_id"]
            i = positions[key]
            items.append(tile(train_x[i], int(train_y[i]), key, row[f"{prefix}{j}_cosine"]))
        return "".join(items)

    blocks = []
    for r in rows:
        if not r["all_12_wrong"]:
            continue
        i, t, p = r["id"], r["true_label"], r["plurality_12"]
        outcome = ""
        fixed = False
        if "E" in r:
            fixed = t in (r["E"], r["F"])
            outcome = "<p>" + "　".join(
                f"{title}：{NAMES[r[k]]} {'✓' if r[k] == t else '×'}"
                for title, k in (("E 监督对比", "E"), ("F 关联组训练", "F"))) + "</p>"
        blocks.append(f"""<article id="case-{i}" data-rescued="{int(fixed)}" data-id="{i}" data-label="{t}" data-rank="{r['first_true_rank']}"
        data-votes="{r['plurality_votes']}"><h2>#{i} · 真实：{NAMES[t]}　最高票：{NAMES[p]}（{r['plurality_votes']}/12）</h2>
        {outcome}
        <p>前 20 张近邻中有 <b>{r['true_in_20']}</b> 张同类，第一张同类排名 <b>{r['first_true_rank']}</b>。</p>
        <section><div>查询图{tile(x[i], t, i)}</div><div>不限制类别 · 最近 3 张<aside>{matches(r, 'nn')}</aside></div>
        <div>仅查看真实类别 · 最近 3 张<aside>{matches(r, 'same')}</aside></div></section></article>""")
    options = "".join(f'<option value="{i}">{name}</option>' for i, name in enumerate(NAMES))
    page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>126 张共同错题 · 训练近邻</title>
<style>
body{margin:auto;max-width:1120px;background:#f0f4f6;color:#173447;font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif;padding:18px}
h1{font-size:26px}h2{margin:0;font-size:18px}p{margin:5px 0 14px}nav{display:flex;gap:10px;flex-wrap:wrap;align-items:center;
position:sticky;top:0;background:#163a4d;padding:14px;color:white;border-radius:10px}
input,select,button{padding:7px;border:0;border-radius:6px;font:inherit;max-width:185px}article{margin-top:14px;padding:16px;background:white;border-radius:12px}
section{display:grid;gap:20px;grid-template-columns:1fr 3fr 3fr}aside{display:flex;gap:9px}
figure{margin:6px 0 0;flex:1;min-width:0}img{display:block;image-rendering:pixelated;width:100%;aspect-ratio:1;border-radius:5px}
small{display:block;color:#58727f}b{color:#007769}figcaption{font-size:14px}
@media(max-width:680px){section{grid-template-columns:1fr;gap:10px}section>div:first-child{width:32%}nav{position:static}}
</style><h1>126 张共同错题 · 训练近邻</h1>
<p>官方 CIFAR-10 去重测试集里 12 个模型均答错的图片，不是竞赛私榜。ID 是去重后的行号。
相似度由整簇随机对照的分类前特征计算，越高越接近。最高票并列时显示编号较小的类别。</p>
<p>中间不看标签，右侧按真实标签筛选，仅供诊断。特征相似并非人工外观判定；此清单不用于训练选样。</p>
<nav><select id="category" aria-label="真实类别"><option value="">全部类别</option>__OPTIONS__</select>
<label id="newgroup"><input id="recovered" type="checkbox">新模型救回</label>
<input type="search" id="query" placeholder="去重官方行号"><label><input id="missing" type="checkbox">前 20 无同类</label>
<select id="order" aria-label="排序"><option value="rank">同类排名最远优先</option><option value="votes">一致程度最高优先</option>
<option value="id">按编号升序</option></select><button id="reset">重置</button><span id="count"></span></nav>
<main>__BLOCKS__</main><script>
const get=id=>document.getElementById(id),cards=[...document.querySelectorAll('article')];
get('newgroup').hidden=!cards.some(a=>a.dataset.rescued==='1');
function render(){const k=get('order').value,group=get('category').value,q=get('query').value.trim();
cards.sort((a,b)=>(k==='id'?1:-1)*(+a.dataset[k]-b.dataset[k])||a.dataset.id-b.dataset.id);
let shown=0;for(const a of cards){const d=a.dataset;a.hidden=!!((group&&d.label!==group)||(q&&q!==d.id)||(get('missing').checked&&+d.rank<=20)||(get('recovered').checked&&d.rescued!=='1'));if(!a.hidden)shown++}
document.querySelector('main').replaceChildren(...cards);get('count').textContent=shown+' / '+cards.length}
for(const k of ['category','query','missing','order','recovered'])get(k).oninput=render;
get('reset').onclick=()=>{get('category').value=get('query').value='';get('order').value='rank';get('missing').checked=get('recovered').checked=false;render()};render()
</script></html>"""
    path.write_text(page.replace("__OPTIONS__", options).replace("__BLOCKS__", "".join(blocks)), encoding="utf-8")


@torch.inference_mode()
def main():
    from train_airbench import normalized

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--outcomes", nargs=2, type=Path, help="E and F evaluation runs to annotate on the same cards")
    parser.add_argument("--compare", nargs="+", type=Path,
                        help="Also measure neighbors of the same fixed IDs in new checkpoints")
    args = parser.parse_args()
    out = args.output
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error("Choose a new or empty output directory")
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark_limit = 3
    control = RECENT["control"]
    split = read_json(control / "split.json")
    digest = sha256(control / "split.json")
    checkpoint = sha256(control / "96-small/final.pt")
    baseline = read_json(ROOT / "baseline.json")
    if baseline["split_sha256"] != digest or baseline["models"]["control"]["sha256"] != checkpoint:
        raise ValueError("Reference checkpoint or training split changed")
    train, val, held, manifest = load_data(cache_path="outputs/accuracy_pixels.pt")
    (train_x, train_y), _ = replay(train, val, split, manifest)
    test = TestImages("test_images", transform=cifar_pixels)
    _, template = read_template("sample_submission.csv")
    validate_image_ids(test, template)
    pos = {key: i for i, key in enumerate(test.ids)}
    competition = torch.stack([test[pos[i]] for i, _ in template])
    x, y, _, source, _ = independent_images(None, torch.cat([train[0], val[0], held[0]]), competition, "cuda")
    ref = read_json(DEFAULT_AUDIT / "summary.json")["official_source"]
    for field in ("sha256", "retained_indices_sha256", "retained_pixels_sha256", "competition_pixels_sha256"):
        if source[field] != ref[field]:
            raise ValueError(f"Changed official source: {field}")
    votes8, votes12, hard, missed, hashes = predictions(y, source)
    model, cfg = load_series(control, "96-small", digest)
    backbone = model[:-2]

    def embed(images):
        return torch.cat([backbone(normalized(b, cfg["mean"], cfg["std"])).float() for b in images.split(512)])

    print("Frozen 126/386 confirmed. Computing neighbors...", flush=True)
    ids, scores, same, true_scores, rank = nearest(embed(train_x), embed(x), train_y, y)
    near = train_y[ids]
    mode8 = votes8.mode(1).values
    mode12 = torch.full_like(y, -1)
    mode12[hard] = votes12.mode(1).values
    groups = {"all12_wrong": missed, "other_hard": hard & ~missed, "rest": ~hard}
    report = {
        "scope": "diagnostic only; not a sampler or leaderboard estimate",
        "feature": "single-view control 96-small, centered on 45k training vectors, cosine similarity",
        "rank": "one plus count of strictly more similar training features",
        "plurality": "eight archived predictions for all groups, additionally twelve within fixed 386; ties favor smaller ID",
        "control_sha256": checkpoint, "split_sha256": digest, "sources": hashes, "official": source,
        "groups": {k: describe(m, y, near, scores, true_scores, rank, mode8) for k, m in groups.items()},
        "twelve_vote_groups": {k: describe(m, y, near, scores, true_scores, rank, mode12)
                               for k, m in groups.items() if k != "rest"},
    }
    if args.compare:
        report["additional_models"] = {}
        for run in args.compare:
            locked = read_json(run / "training_scores.json")
            if sha256(run / "96-small/final.pt") != locked["checkpoint_sha256"]:
                raise ValueError("New checkpoint hash mismatch")
            candidate, candidate_cfg = load_series(run, "96-small", digest)
            if candidate_cfg["mean"] != cfg["mean"] or candidate_cfg["std"] != cfg["std"]:
                raise ValueError("Different preprocessing")
            backbone = candidate[:-2]
            near_idx, sim, _, true_sim, new_rank = nearest(embed(train_x), embed(x), train_y, y)
            report["additional_models"][str(run)] = {
                "sha256": locked["checkpoint_sha256"],
                "groups": {k: describe(m, y, train_y[near_idx], sim, true_sim, new_rank, mode8)
                           for k, m in groups.items()},
                "twelve_vote_groups": {k: describe(m, y, train_y[near_idx], sim, true_sim, new_rank, mode12)
                                       for k, m in groups.items() if k != "rest"},
            }
        write_report(out / "feature_comparison.json", report)
        return
    rows = []
    for i, guesses in zip(hard.nonzero().flatten().tolist(), votes12.tolist(), strict=True):
        common = int(mode12[i])
        row = dict(id=i, true_label=int(y[i]), all_12_wrong=int(missed[i]), plurality_12=common,
                   plurality_votes=guesses.count(common), true_in_20=int((near[i] == y[i]).sum()),
                   plurality_in_20=int((near[i] == common).sum()), first_true_rank=int(rank[i]),
                   gap=float(scores[i, 0] - true_scores[i, 0]))
        for prefix, neighbors, cos in (("nn", ids, scores), ("same", same, true_scores)):
            for j in range(3):
                ix = int(neighbors[i, j])
                row[f"{prefix}{j+1}_train_id"] = split["train_ids"][ix]
                row[f"{prefix}{j+1}_label"] = int(train_y[ix])
                row[f"{prefix}{j+1}_cosine"] = round(float(cos[i, j]), 6)
        rows.append(row)
    report["class_names"] = list(CLASS_NAMES)
    if args.outcomes:
        for key, root in zip("EF", args.outcomes, strict=True):
            summary = read_json(root / "independent/summary.json")
            if (summary["official"]["hard_ids_sha256"] != LOCKED["official"][1] or
                    summary["official_source"]["retained_pixels_sha256"] != source["retained_pixels_sha256"] or
                    sha256(root / "96-small/final.pt") != summary["trial"]["sha256"]):
                raise ValueError("Results do not belong to this diagnostic")
            with (root / "independent/official_hard.csv").open(newline="") as stream:
                for row, outcome in zip(rows, csv.DictReader(stream), strict=True):
                    if row["id"] != int(outcome["id"]) or row["true_label"] != int(outcome["true_label"]):
                        raise ValueError("Image ID or class mismatch")
                    row[key] = int(outcome["trial"])
            report[key] = {"checkpoint": summary["trial"]["sha256"],
                           "corrected_ids": [r["id"] for r in rows if r["all_12_wrong"] and r[key] == r["true_label"]]}
    report["all12_wrong_pairs"] = Counter(f"{CLASS_NAMES[r['true_label']]}->{CLASS_NAMES[r['plurality_12']]}"
                                          for r in rows if r["all_12_wrong"]).most_common()
    out.mkdir(parents=True, exist_ok=True)
    with (out / "neighbors.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    html_board(out / "neighbors.html", rows, x, train_x, split["train_ids"], train_y)
    write_report(out / "summary.json", report)
    print(report["groups"], report["twelve_vote_groups"]["all12_wrong"], flush=True)


if __name__ == "__main__":
    main()
