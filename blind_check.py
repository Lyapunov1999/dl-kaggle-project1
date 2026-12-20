"""Blinded legibility diagnostic. Never supply its answers to a model, sampler or selector."""

import argparse
import csv
import base64
import io
import random
from collections import Counter
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from accuracy_data import load_data
from external_shift import independent_images
from frozen_hard import DEFAULT_AUDIT, read_frozen
from predict import TestImages, cifar_pixels, read_template, validate_image_ids
from train_accuracy import read_json, sha256
from experiment import write_json


def panel_ids(hard, labels, seed):
    """All 386 hard images plus 126 controls in roughly the same class proportions."""
    rng = random.Random(seed)
    selected = hard.nonzero().flatten().tolist()
    counts = Counter(labels[selected].tolist())
    quota = {k: 126 * n // len(selected) for k, n in counts.items()}
    for k in sorted(counts, key=lambda k: -(126 * counts[k] % len(selected)))[:126 - sum(quota.values())]:
        quota[k] += 1
    for k, n in sorted(quota.items()):
        selected.extend(rng.sample(((labels == k) & ~hard).nonzero().flatten().tolist(), n))
    if len(set(selected)) != 512:
        raise ValueError("Expected 512 different images")
    return selected


def sheets(folder, images, ids, seed):
    order = list(ids)
    random.Random(seed).shuffle(order)
    folder.mkdir()
    for page in range(8):
        grid = Image.new("RGB", (8 * 120 + 35, 8 * 120 + 35), "white")
        draw = ImageDraw.Draw(grid)
        for i in range(8):
            draw.text((10, 85 + i * 120), str(i + 1), fill="black")
            draw.text((85 + i * 120, 10), str(i + 1), fill="black")
        for j, idx in enumerate(order[page * 64:(page + 1) * 64]):
            tile = Image.fromarray(images[idx].permute(1, 2, 0).numpy())
            grid.paste(tile.resize((112, 112), Image.Resampling.NEAREST),
                       (35 + (j % 8) * 120, 35 + (j // 8) * 120))
        grid.save(folder / f"{page + 1}.png")
    return order


def prepare(directory, previous):
    train, val, test, _ = load_data(cache_path="outputs/accuracy_pixels.pt")
    samples = TestImages("test_images", transform=cifar_pixels)
    _, template = read_template("sample_submission.csv")
    validate_image_ids(samples, template)
    by_id = {k: i for i, k in enumerate(samples.ids)}
    comp = torch.stack([samples[by_id[k]] for k, _ in template])
    x, y, _, source, _ = independent_images(None, torch.cat((train[0], val[0], test[0])), comp, "cuda")
    archived = read_json(DEFAULT_AUDIT / "summary.json")["official_source"]
    for k in ("sha256", "retained_indices_sha256", "retained_pixels_sha256", "competition_pixels_sha256"):
        if source[k] != archived[k]:
            raise ValueError("Wrong external images")
    _, _, hard = read_frozen(DEFAULT_AUDIT / "official.csv", range(len(y)), y)
    with previous.open(newline="") as f:
        prior = {int(r["id"]): r for r in csv.DictReader(f)}
    if set(prior) != set(torch.where(hard)[0].tolist()):
        raise ValueError("Different hard group")
    ids = panel_ids(hard, y, 620)
    directory.mkdir(parents=True, exist_ok=False)
    orders = {k: sheets(directory / k, x, ids, seed) for k, seed in (("a", 4983), ("b", 7210))}
    key = {"source": source["retained_pixels_sha256"], "prior": sha256(previous), "orders": orders,
           "truth": {i: int(y[i]) for i in ids},
           "group": {i: ("control" if i not in prior else "missed" if prior[i]["correct_models"] == "0"
                         else "other_hard") for i in ids}}
    write_json(directory / "key.json", key)
    print("Blinded panels:", len(ids), sha256(directory / "key.json"))


def decode(path, order):
    lines = path.read_text(encoding="utf-8-sig").split()
    if len(lines) != 64 or any(len(s) != 8 or not s.isascii() or not s.isdigit() for s in lines):
        raise ValueError(f"Expected 64 rows of 8 class digits: {path}")
    return dict(zip(order, map(int, "".join(lines)), strict=True))


def review_board(directory, key, reads, prior, trial=None):
    """Decode the already frozen response sheets, never write into a training data path."""
    names = ["飞机", "汽车", "鸟", "猫", "鹿", "狗", "蛙", "马", "船", "卡车"]
    positions = {i: j for j, i in enumerate(key["orders"]["a"])}
    images = []
    for k in range(1, 9):
        with Image.open(directory / "a" / f"{k}.png") as grid:
            images.append(grid.copy())
    records = []
    for i, row in prior.items():
        a, b = reads["a"][i], reads["b"][i]
        truth = key["truth"][str(i)]
        if truth != int(row["true_label"]):
            raise ValueError("Prior and panel truths differ")
        result = "both" if a == b == truth else "same_error" if a == b else "one" if truth in (a, b) else "neither"
        votes = Counter(int(row[k]) for k in list(row)[2:-2])
        if sum(votes.values()) != 17 or votes[truth] != int(row["correct_models"]):
            raise ValueError("Prior vote counts are inconsistent")
        mode = min(votes, key=lambda c: (-votes[c], c))
        records.append(dict(id=i, true_label=truth, read_a=a, read_b=b, outcome=result,
                            correct_models=votes[truth], mode=mode, mode_votes=votes[mode]))
        if trial is not None:
            if int(trial[i]["true_label"]) != truth:
                raise ValueError("Trial cohort labels differ")
            records[-1]["trial"] = int(trial[i]["trial"])
    records.sort(key=lambda r: (r["correct_models"], -r["mode_votes"], r["id"]))
    with (directory / "inspection.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    cards = []
    for r in records:
        i = r["id"]
        if r["correct_models"]:
            continue
        page, j = divmod(positions[i], 64)
        left, top = 35 + j % 8 * 120, 35 + j // 8 * 120
        buffer = io.BytesIO()
        images[page].crop((left, top, left + 112, top + 112)).save(buffer, "PNG")
        data = base64.b64encode(buffer.getvalue()).decode("ascii")
        prediction = "" if trial is None else f"<br>J：{names[r['trial']]} {'✓' if r['trial'] == r['true_label'] else '×'}"
        cards.append(f'''<article data-type="{r['outcome']}"><img alt="样本 {i}" src="data:image/png;base64,{data}">
        <p><b>#{i} · 标签 {names[r['true_label']]}</b><br>历史首选 {names[r['mode']]}（{r['mode_votes']}/17）
        <br>盲读 {names[r['read_a']]} / {names[r['read_b']]}{prediction}</p></article>''')
    html = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1"><title>17 个模型共同错题 · 盲读复查</title>
    <style>body{margin:auto;max-width:1200px;padding:16px;font:16px/1.6 system-ui,sans-serif;background:#eef3f7;color:#13334c}
    h1{font-size:26px}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(176px,1fr));gap:14px;margin-top:20px}
    article{border-radius:12px;overflow:hidden;background:white}article p{padding:0 12px;font-size:14px}img{width:100%;image-rendering:pixelated}
    select{padding:6px;font:inherit}article[data-type=both] b{color:#05755e}</style>
    <h1>17 个模型共同错题 · 盲读复查</h1><p>官方测试集去重后行号，不是竞赛 ID。两次 AI 盲读使用不同顺序，不是人类标注或训练结果。
    历史首选并列时按类别编号选择。这些记录仅供诊断，不能据此认定原标签有误。</p>
    <select aria-label="盲读结果"><option value="">全部</option><option value="both">两次都对</option>
    <option value="one">仅一次正确</option><option value="same_error">两次同错</option>
    <option value="neither">两次均错，答案不同</option></select>　<span></span><main>CARDS</main>
    <script>const select=document.querySelector('select');function update(){let n=0;
    for(const card of document.querySelectorAll('article')){card.hidden=!!select.value && card.dataset.type!==select.value;if(!card.hidden)n++}
    document.querySelector('span').textContent=n+' 张'}select.onchange=update;update()</script></html>"""
    (directory / "review.html").write_text(html.replace("CARDS", "".join(cards)), encoding="utf-8")


def evaluate(directory, previous, trial_root=None):
    key = read_json(directory / "key.json")
    if sha256(previous) != key["prior"]:
        raise ValueError("Archived predictions changed")
    with previous.open(newline="") as f:
        prior = {int(r["id"]): r for r in csv.DictReader(f)}
    reads = {k: decode(directory / f"{k}.txt", order) for k, order in key["orders"].items()}
    trial = None
    if trial_root:
        trial_info = read_json(trial_root / "independent/summary.json")
        if (trial_info["official_source"]["retained_pixels_sha256"] != key["source"]
                or sha256(trial_root / "96-small/final.pt") != trial_info["trial"]["sha256"]):
            raise ValueError("Incompatible trial")
        with (trial_root / "independent/official_hard.csv").open(newline="") as f:
            trial = {int(r["id"]): r for r in csv.DictReader(f)}
        if set(trial) != set(prior):
            raise ValueError("Different hard group")
    report = {"scope": "AI visual reads only; not an Airbench score or human annotation",
              "key_sha256": sha256(directory / "key.json"),
              "responses": {k: sha256(directory / f"{k}.txt") for k in reads}, "groups": {}}
    for group in ("control", "missed", "other_hard", "hard"):
        ids = [int(i) for i, g in key["group"].items() if (g != "control" if group == "hard" else g == group)]
        counts = Counter()
        for i in ids:
            a, b, y = reads["a"][i], reads["b"][i], key["truth"][str(i)]
            counts.update(a_correct=int(a == y), b_correct=int(b == y), agree=int(a == b),
                          both_correct=int(a == b == y), same_wrong=int(a == b != y),
                          neither_correct=int(y not in (a, b)))
        report["groups"][group] = dict(n=len(ids), **counts)
        if trial and group != "control":
            report["groups"][group]["trial_correct"] = sum(int(trial[i]["trial_correct"]) for i in ids)
    if trial:
        report["trial_sha256"] = trial_info["trial"]["sha256"]
    review_board(directory, key, reads, prior, trial)
    write_json(directory / "results.json", report)
    print(report["groups"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "evaluate"])
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--trial", type=Path, help="Add the post-lock J result to the blind comparison")
    args = parser.parse_args()
    if args.action == "prepare":
        torch.set_num_threads(8)
        prepare(args.directory, args.previous)
    else:
        evaluate(args.directory, args.previous, args.trial)
