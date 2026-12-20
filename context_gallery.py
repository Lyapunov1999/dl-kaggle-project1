"""Offline visual review of original training PNGs and paired validation errors."""
import argparse
import base64
import csv
from pathlib import Path

from train_accuracy import read_json

NAMES = "飞机 汽车 鸟 猫 鹿 狗 蛙 马 船 卡车".split()
HTML = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>图片外观与反复错判 · CIFAR-10</title>
<style>
body{max-width:1100px;margin:auto;padding:24px;background:#f6f6f1;color:#172f32;font:16px/1.65 system-ui,sans-serif}
h1,h2{line-height:1.35}h2{margin-top:36px}p{max-width:850px}header,small{color:#436763}
section{display:grid;grid-template-columns:repeat(auto-fill,minmax(153px,1fr));gap:12px;margin:14px 0}
article{padding:12px;background:white;border:1px solid #d9dfda;border-radius:8px;font-size:14px}
img{width:100%;aspect-ratio:1;display:block;background:#e9efea;margin-bottom:6px}
b,small{display:block}table{width:100%;font-variant-numeric:tabular-nums;border-collapse:collapse}
th,td{text-align:right;padding:6px 8px;border-bottom:1px solid #ccd8d1}td:first-child,th:first-child{text-align:left}
summary{cursor:pointer;font-weight:bold;padding:10px 0;border-bottom:1px solid #ccd8d1}
.plot{display:flex;gap:6px;align-items:end;height:180px;margin:36px 0}
.plot div{background:#24736b;flex:1;text-align:center;color:white;min-width:0}
.plot span{position:relative;top:-26px;color:#172f32;font-size:clamp(10px,1.4vw,15px)}
@media(max-width:580px){body{padding:12px}table{font-size:13px}td,th{padding:5px 2px}}
</style><header>CIFAR-10　/　数据诊断　·　项目原始图片</header>
<h1>哪些图反复分错？</h1>
<p>原始十类各 5,000 张。以下诊断来自旧划分的 45,000 张训练图，每类 4,500 张。
第 12、15、18 轮由没训练过该图的同一折模型预测；至少两次错算反复错，三次都错成同一类另列。
不是三套独立模型，也不是私榜错题。</p>"""


def rows(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        return [{k: int(v) for k, v in row.items() if v} for row in csv.DictReader(file)]


def card(row, candidate=None):
    key = row["id"]
    src = base64.b64encode(Path(f"train_images/train_{key:05d}.png").read_bytes()).decode("ascii")
    if candidate == "both":
        description = f"对照 {NAMES[row['control']]} · 加权 {NAMES[row['weighted']]} · 回放 {NAMES[row['style']]}"
    elif candidate:
        title = "加权" if candidate == "weighted" else "回放"
        description = f"对照 {NAMES[row['control']]} → {title} {NAMES[row[candidate]]}"
    else:
        description = f"三次判{NAMES[row['pred18']]} · 边缘猜{NAMES[row['border_guess']]}"
    return (f'<article><img loading="lazy" alt="训练图片 {key}" src="data:image/png;base64,{src}">'
            f'<b>#{key}　标签：{NAMES[row["label"]]}</b>{description}'
            f'<small>边缘典型度：第 {row["decile"] + 1} 档</small></article>')


def gallery(run):
    report = read_json(run / "diagnosis.json")
    out = [HTML, "<table><tr><th>类别</th><th>反复错</th><th>错率</th><th>三次同错</th>"
           "<th>最不典型 20% 错率</th><th>最典型 20% 错率</th></tr>"]
    for name, stats in zip(NAMES, report["by_class"].values(), strict=True):
        rates = [s["repeated"] / s["n"] for s in (stats, stats["bottom20"], stats["top20"])]
        out.append(f'<tr><td>{name}</td><td>{stats["repeated"]}</td><td>{rates[0]:.2%}</td>'
                   f'<td>{stats["same_mistake"]}</td><td>{rates[1]:.2%}</td><td>{rates[2]:.2%}</td></tr>')
    out.append('</table><h2>从不典型到典型：每档 4,500 张的反复错判率</h2>'
               '<p>只看最外圈 4 像素的颜色、明暗变化和纹理，用折外分类器给真实类别打分，'
               '在各类别内从低到高分十档。外圈可能包含主体，并不等于纯背景。</p><div class="plot">')
    for r in report["by_decile"]:
        rate = r["repeated"] / r["n"]
        out.append(f'<div style="height:{rate * 900:.2f}px"><span>{rate:.1%}</span></div>')
    out.append("</div>")
    for folder, candidate, method in [(run, "weighted", "类内加权"), (run / "style", "style", "变色回放")]:
        if not (folder / "scores.json").exists():
            continue
        scores = read_json(folder / "scores.json")
        out.append(f"<h2>新划分 · {method}与等权对照，均训练 37 轮</h2><table><tr><th>评估集</th><th>对照</th>"
                   f"<th>{method}</th><th>改对</th><th>改错</th></tr>")
        for key, title in (("validation", "整簇验证"), ("heldout", "随机留出"), ("official", "去重官方测试")):
            if key not in scores:
                continue
            for group, label in (("all", title), ("bottom20", "其中：最不典型 20%"), ("frozen_hard", "其中：固定难例")):
                if group in scores[key]:
                    r = scores[key][group]
                    out.append(f'<tr><td>{label} ({r["total"]})</td><td>{r["control"]["accuracy"]:.2%}</td>'
                               f'<td>{r[candidate]["accuracy"]:.2%}</td><td>{r["fixes"]}</td><td>{r["breaks"]}</td></tr>')
        out.append("</table><p>子集可能重叠。固定难例由五个旧模型至少三个答错定义。"
                   "各评估集按类分别划档，没有使用竞赛真值。</p>")
        dev = rows(folder / "validation.csv")
        for a, b, title in [(False, True, "改对"), (True, False, "改错"), (False, False, "两组仍错")]:
            group = [r for r in dev if (r["control"] == r["label"]) == a and (r[candidate] == r["label"]) == b]
            out.append(f"<details><summary>新验证集 · {method} · {title}　{len(group)} 张</summary><section>")
            out.extend(card(r, candidate) for r in sorted(group, key=lambda r: r["decile"]))
            out.append("</section></details>")
    if (run / "heldout.csv").exists() and (run / "style/heldout.csv").exists():
        old, new = rows(run / "heldout.csv"), rows(run / "style/heldout.csv")
        fixed = []
        for a, b in zip(old, new, strict=True):
            if any(a.get(k) != b.get(k) for k in ("id", "label", "control", "decile", "frozen_hard")):
                raise ValueError("Mismatched holdout evaluations")
            if a.get("frozen_hard"):
                fixed.append(dict(a, style=b["style"]))
        if fixed:
            out.append("<h2>随机留出 · 五个旧模型至少三个出错</h2>"
                       "<p>三组新模型均未训练过这些图。数字为课程训练 ID，不是竞赛 ID。</p>")
            for all_wrong, title in [(True, "三组新模型仍全错"), (False, "至少一组新模型答对")]:
                group = [r for r in fixed if all(r[k] != r["label"] for k in ("control", "weighted", "style")) == all_wrong]
                out.append(f"<details><summary>{title}　{len(group)} 张</summary><section>")
                out.extend(card(r, "both") for r in sorted(group, key=lambda r: r["decile"]))
                out.append("</section></details>")
    stable = {r["id"]: r for r in rows(run / "border_oof.csv") if r["same_wrong"]}
    out.append("<h2>旧训练集 · 三次错成同一类</h2><p>先看几个例子：水面上的飞机、远景中的狗和天空中的鸟。"
               "有的目标很小，有的轮廓和场景都像另一类。标签来自原始文件，未改动。</p><section>")
    out.extend(card(stable[i]) for i in (3644, 1538, 7398, 303, 5867, 6041) if i in stable)
    out.append("</section><p>展开查看每类全部三次同错图片，按边缘典型度从低到高排列。</p>")
    for k, name in enumerate(NAMES):
        group = [r for r in stable.values() if r["label"] == k]
        out.append(f"<details><summary>{name}　{len(group)} 张</summary><section>")
        out.extend(card(r) for r in sorted(group, key=lambda r: r["decile"]))
        out.append("</section></details>")
    (run / "review.html").write_text("".join(out) + "</html>", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    gallery(parser.parse_args().run)
