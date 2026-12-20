"""Render the six-arm 100-epoch early-stopping study using only local metrics CSVs."""

import argparse
import csv
from datetime import datetime
import math
from pathlib import Path
from tempfile import NamedTemporaryFile


ARMS = {
    "A": ("Fast · 基线", "#0066ac"),
    "B": ("Fast · AA", "#bf5100"),
    "C": ("Shake 32d", "#007d63"),
    "D": ("Shake 32d · AA", "#b03376"),
    "E": ("Shake 40d · AA", "#6443b1"),
    "C0": ("Shake 32d · 原配方", "#60584a"),
}
COLUMNS = {
    "epoch": ("轮", ".0f"), "train_loss": ("训练损失", ".4f"),
    "train_augmented_acc": ("增强训练准确率", ".2%"), "val_loss": ("验证损失", ".4f"),
    "val_acc": ("验证准确率", ".2%"), "val_tta_acc": ("验证 TTA", ".2%"),
    "lr_end": ("轮末学习率", ".5g"), "train_seconds": ("训练 / 秒", ".2f"),
    "seconds": ("整轮 / 秒", ".2f"), "best_epoch": ("当时最佳轮", ".0f"),
}


def read_rows(path):
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = []
        for raw in csv.DictReader(source):
            row = {}
            for key in COLUMNS:
                value = float(raw.get(key) or "nan")
                row[key] = value if math.isfinite(value) else None
            if row["epoch"] is not None:
                rows.append(row)
        return sorted(rows, key=lambda r: r["epoch"])


def display(key, value):
    return "—" if value is None else format(value, COLUMNS[key][1])


def chart(groups, key):
    """SVG with native point tooltips. Never impute validation loss from accuracy."""
    title = COLUMNS[key][0]
    series = {arm: [(r["epoch"], r[key]) for r in rows if r[key] is not None]
              for arm, rows in groups.items()}
    values = [v for points in series.values() for _, v in points]
    if not values:
        return f'<section><h2>{title}</h2><p class="empty">尚无实测记录</p></section>'
    if key == "lr_end":
        # A single linear axis would hide the 0.01 schedule next to Fast's peak.
        title += " · 对数刻度（含零）"
        ticks = [0] + [10. ** p for p in range(-4, 1 + math.ceil(math.log10(max(1e-4, max(values)))))]
        scale = lambda v: math.log10(1 + v * 1e5)
    else:
        top = 1.0 if key == "val_acc" else max(.1, math.ceil(max(values) * 10) / 10)
        ticks = [top * k / 5 for k in range(6)]
        scale = float
    x = lambda ep: 59 + ep * 5
    y = lambda v: 220 - 197 * scale(v) / scale(ticks[-1])
    svg = [f'<section><h2>{title}</h2><svg viewBox="0 0 580 253" role="img" aria-label="{title}随轮次变化">']
    for tick in ticks:
        label = f"{tick:.0%}" if key == "val_acc" else f"{tick:g}"
        svg.append(f'<path d="M59 {y(tick):.1f}h500" stroke="#dce3e7"/>'
                   f'<text text-anchor="end" x="51" y="{y(tick)+4:.1f}">{label}</text>')
    for ep in range(0, 101, 10):
        svg.append(f'<text text-anchor="middle" x="{x(ep)}" y="241">{ep}</text>')
    for arm, points in series.items():
        if not points:
            continue
        svg.append(f'<g data-arm="{arm}" fill="{ARMS[arm][1]}">')
        previous, path, dots = -100, [], []
        for ep, value in points:
            command = "L" if ep - previous <= (5 if key.startswith("val_") else 1) else "M"
            cx, cy = x(ep), y(value)
            path.append(f'{command}{cx:g},{cy:.2f}')
            dots.append(f'<circle cx="{cx:g}" cy="{cy:.2f}" r="{2.8 if key.startswith("val_") else 1.6}">'
                        f'<title>{arm} · 第 {ep:g} 轮 · {display(key, value)}</title></circle>')
            previous = ep
        dash = ' stroke-dasharray="5 3"' if arm in ("B", "D", "E") else ""
        svg.append(f'<path fill="none" stroke="{ARMS[arm][1]}" stroke-width="2"{dash} d="{" ".join(path)}"/>')
        svg.extend(dots)
        svg.append('</g>')
    return "".join(svg) + "</svg></section>"


STYLE = """
*{box-sizing:border-box}body{font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif;color:#152e40;
background:#f3f6f7;margin:auto;max-width:1350px;padding:3vw;font-variant-numeric:tabular-nums}
h1{margin:0;font-size:clamp(22px,3vw,34px)}h2{font-size:17px;margin:0 0 8px}p{color:#526775}
nav,main{display:grid;grid-template-columns:repeat(6,1fr);gap:10px;margin:18px 0}
main{grid-template-columns:1fr 1fr}section,label,details{background:white;border:1px solid #dbe4e8;
border-radius:10px;padding:15px;min-width:0}label{border-top:4px solid var(--ink);padding:11px}
label,summary{cursor:pointer}label b{color:var(--ink);font-size:18px}input{accent-color:var(--ink)}
small{display:block;color:#526775}svg{display:block;width:100%;font-size:12px;fill:#526775}
circle:hover{r:5}.empty{display:grid;place-items:center;min-height:180px}details{margin:8px 0}
summary{font-weight:600}.scroll{overflow:auto}table{width:100%;white-space:nowrap;border-collapse:collapse;
font-size:14px;text-align:right}th,td{padding:7px 10px;border-bottom:1px solid #e5eaed}th{color:#526775}
tr:hover{background:#f1f7fb}@media(max-width:960px){nav{grid-template-columns:repeat(3,1fr)}}
@media(max-width:750px){nav{grid-template-columns:repeat(2,1fr)}main{grid-template-columns:1fr}}
"""


def render(root):
    groups = {arm: read_rows(root / arm / "metrics.csv") for arm in ARMS}
    title = "CIFAR-10 · 100 轮早停实验"
    parts = [f'<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
             f'<meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title>'
             f'<style>{STYLE}</style><body><h1>{title}</h1>'
             f'<p>课程训练与开发验证记录 · 生成于 {datetime.now().astimezone():%Y-%m-%d %H:%M:%S %z}。'
             '勾选组别显示曲线，悬停查看实测点；虚线为 AutoAugment（AA）。</p><nav>']
    for arm, rows in groups.items():
        name, color = ARMS[arm]
        val = next((r for r in reversed(rows) if r["val_acc"] is not None), None)
        progress = f'已记录 {rows[-1]["epoch"]:g} 轮' if rows else '尚无记录'
        score = f'验证 {val["val_acc"]:.2%} · 第 {val["epoch"]:g} 轮' if val else "验证 —"
        parts.append(f'<label style="--ink:{color}"><input type="checkbox" checked value="{arm}"> '
                     f'<b>{arm}</b><br>{name}<small>{progress}</small><small>{score}</small></label>')
    parts.append('</nav><main>')
    parts.extend(chart(groups, key) for key in ("train_loss", "val_loss", "val_acc", "lr_end"))
    parts.append('</main><p>横轴为训练轮次；验证准确率为单视图。新记录每 5 轮验证，历史记录保留原频率。'
                 '线段仅连接观测点，未测或未保存的指标显示为 —，不补算。训练损失受标签平滑等配方影响，不宜直接跨架构比较。</p>'
                 '<h2>各组最近 20 轮 · 从新到旧</h2>')
    headers = "".join(f"<th>{name}</th>" for name, _ in COLUMNS.values())
    for arm, rows in groups.items():
        parts.append(f'<details><summary>{arm} · {ARMS[arm][0]} · {min(20,len(rows))} 条</summary>'
                     f'<div class="scroll"><table><thead><tr>{headers}</tr></thead><tbody>')
        for row in reversed(rows[-20:]):
            parts.append("<tr>" + "".join(f"<td>{display(k, row[k])}</td>" for k in COLUMNS) + "</tr>")
        parts.append("</tbody></table></div></details>")
    parts.append("""<script>document.querySelectorAll('input').forEach(box => {
      box.onchange = () => document.querySelectorAll('[data-arm="'+box.value+'"]').forEach(
        series => series.style.display = box.checked ? '' : 'none');
    });</script></body></html>""")
    root.mkdir(parents=True, exist_ok=True)
    target = root / "curves.html"
    with NamedTemporaryFile("w", dir=root, encoding="utf-8", delete=False) as temp:
        temp.write("".join(parts))
    Path(temp.name).replace(target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    print(render(parser.parse_args().root))
