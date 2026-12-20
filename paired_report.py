"""Post-selection statistics and self-contained H386 gallery for paired_eval."""

from base64 import b64encode
from io import BytesIO
from itertools import combinations
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from PIL import Image

from compare_accuracy import VIEWS, paired_exact_p, write_report
from data import CLASS_NAMES


ARMS = {"A0": "历史 FastCifar", "A": "FastCifar", "B": "FastCifar + AA",
        "C0": "Shake 32 无 Cutout", "C": "Shake 32", "D": "Shake 32 + AA", "E": "Shake 40 + AA"}
PAIRS = {"汽车↔卡车": (1, 9), "飞机↔船": (0, 8), "猫↔狗": (3, 5)}
NAMES = "飞机 汽车 鸟 猫 鹿 狗 蛙 马 船 卡车".split()
VIEW_NAMES = {"single_view": "单", "six_view": "六"}
SPLITS = {"validation": "分层验证", "heldout": "随机留出", "official": "官方去重", "cifar102": "10.2 去重",
          "H386": "历史难例", "ordinary": "普通", "common97": "共同错", "persistent95": "仍全错"}


def scores(z, y):
    """Stable tie handling matches argmax (lowest class index). Rows = truth."""
    order = z.argsort(dim=1, descending=True, stable=True)
    hit = order == y[:, None]
    top = {f"top{k}": int(hit[:, :k].sum()) for k in (1, 2, 3, 5)}
    cm = torch.bincount(y * 10 + order[:, 0], minlength=100).view(10, 10)
    recall = {name: int(cm[i, i]) / int(row.sum()) if row.sum() else None
              for i, (name, row) in enumerate(zip(CLASS_NAMES, cm, strict=True))}
    pairs = {name: int(cm[a, b] + cm[b, a]) for name, (a, b) in PAIRS.items()}
    return dict(n=len(y), accuracy=top["top1"] / len(y), **top,
                recall=recall, confusion=cm.tolist(), confusions_both_ways=pairs)


def linear_cka(left, right, classes=None):
    """Linear kernel alignment, optionally removing class means for diagnosis."""
    def centered(tensor):
        if classes is None:
            return tensor - tensor.mean(0)
        residual = tensor.clone()
        for label in classes.unique():
            mask = classes == label
            residual[mask] -= tensor[mask].mean(0)
        return residual

    x, y = centered(left.double()), centered(right.double())
    denominator = torch.linalg.vector_norm(x.T @ x) * torch.linalg.vector_norm(y.T @ y)
    return float((x.T @ y).square().sum() / denominator) if denominator else None


def pair_metrics(base, trial, y):
    """Agreement of *errors* is not the same as agreement of predicted labels."""
    a, b = base != y, trial != y
    both = int((a & b).sum())
    n, na, nb = len(y), int(a.sum()), int(b.sum())
    fixed, broken = na - both, nb - both
    denom = math.sqrt(na * nb * (n - na) * (n - nb))
    result = dict(n=n, fixes=fixed, breaks=broken, net=fixed-broken, both_wrong=both,
                  both_wrong_same_class=int((a & b & (base == trial)).sum()),
                  error_phi=(n * both - na * nb) / denom if denom else None,
                  oracle_accuracy=1 - both / n, delta_pp=100 * (fixed-broken) / n,
                  exact_p=paired_exact_p(fixed, broken))
    result["confusions"] = {}
    for label, (i, j) in PAIRS.items():
        before, after = [((y == i) & (p == j)) | ((y == j) & (p == i)) for p in (base, trial)]
        # A confusion avoided by a switch to another wrong class is not a true fix.
        removed, added = int((before & ~after).sum()), int((~before & after).sum())
        result["confusions"][label] = dict(removed=removed, added=added,
                                           fixed=int((before & ~b).sum()), broken=int((~a & after).sum()),
                                           exact_p=paired_exact_p(removed, added))
    return result


def joint_metrics(predictions, y):
    errors = torch.stack([p != y for p in predictions.values()])
    union = errors.all(0)
    result = dict(arms=list(predictions), n=len(y), all_wrong=int(union.sum()),
                  oracle_accuracy=1 - int(union.sum()) / len(y),
                  unique_correct={name: int(((errors.sum(0) == len(errors)-1) & ~e).sum())
                                  for name, e in zip(predictions, errors, strict=True)})
    if predictions.keys() >= set("ABCD"):
        a, b, c, d = [(predictions[key] == y).double() for key in "ABCD"]
        diff = 100 * ((d-c) - (b-a))
        margin = 1.96 * float(diff.std()) / math.sqrt(len(diff))
        delta = float(diff.mean())
        result["interaction"] = dict(delta_pp=delta, image_normal_95_pp=[delta-margin, delta+margin])
    return result


def analysis(cache, data, masks):
    comparisons = {}
    joint = {}
    for key in (*data, *masks):
        source, mask = ("official", masks[key]) if key in masks else (key, slice(None))
        y = data[source][1][mask]
        joint[key] = {}
        for view in VIEWS:
            pred = {a: val["predictions"][source][view][mask] for a, val in cache.items()}
            joint[key][view] = joint_metrics(pred, y)
            for old, new in combinations(cache, 2):
                row = comparisons.setdefault(f"{new}-{old}", {})
                row.setdefault(key, {})[view] = pair_metrics(pred[old], pred[new], y)
    for old, new in combinations(cache, 2):
        row = comparisons[f"{new}-{old}"]
        left, right = cache[old]["heldout_features"], cache[new]["heldout_features"]
        row["heldout_single_cka"] = linear_cka(left, right)
        row["heldout_within_class_cka"] = linear_cka(left, right, data["heldout"][1])
        for view in VIEWS:
            source = row["official"][view]["delta_pp"]
            dest = row["cifar102"][view]["delta_pp"]
            row["cifar102"][view].update(gap_change_pp=source - dest,
                                         transfer_ratio=dest / source if source > 0 else None)
    return comparisons, joint


def shown(value, fmt=".3f"):
    return "—" if value is None else format(value, fmt)


def findings(models, pairs, joint):
    parts = ["## 10.2 上的增强收益和跨架构差异", ""]
    for label in ("B-A", "D-C", "C-A", "D-B", "E-D"):
        if label not in pairs:
            continue
        pair = pairs[label]
        s = pair["cifar102"]["six_view"]
        single = pair["cifar102"]["single_view"]
        decision = ("未检出显著差异" if s["exact_p"] >= .05 else
                    ("观察到提高" if s["net"] > 0 else "观察到下降"))
        parts.append(f"- **{label}**：单视图 {single['delta_pp']:+.3f} pp，六视图 {s['delta_pp']:+.3f} pp"
                     f"（{decision}，名义 p={s['exact_p']:.3g}）。官方六视图净增 {pair['official']['six_view']['net']:+d} 张"
                     f" = H386 {pair['H386']['six_view']['net']:+d} + 普通 {pair['ordinary']['six_view']['net']:+d}。")
    if "C-A" in pairs and "A-A0" in pairs:
        parts += ["", "同架构 A 与 A0 的类内 CKA 为 "
                  f"{shown(pairs['A-A0']['heldout_within_class_cka'])}，C 与 A 为 "
                  f"{shown(pairs['C-A']['heldout_within_class_cka'])}。A0 仅作历史参照，轮数与选模规则可能不同；"
                  "分类器前的几何不等于具体的视觉线索。"]
    parts += ["", "### 易混类别：六视图、固定样本配对", "",
              "消失/新增统计该双向混淆是否发生。由一种错误变为另一种错误不计入真正改对或误伤。", "",
              "|对比|样本|类别|消失|新增|真正改对|真正误伤|混淆次数变化 p|",
              "|---|---|---|---:|---:|---:|---:|---:|"]
    for label in ("B-A", "D-C", "C-A", "D-B", "D-A", "E-D"):
        if label in pairs:
            for key in ("official", "cifar102"):
                for name, item in pairs[label][key]["six_view"]["confusions"].items():
                    parts.append(f"|{label}|{SPLITS[key]}|{name}|{item['removed']}|{item['added']}|"
                                 f"{item['fixed']}|{item['broken']}|{item['exact_p']:.3g}|")
    parts += ["", "### 共同错误与互补上限", "",
              "以下上限含表内所有已评估模型（包括历史 A0），只作事后诊断；独对指仅该模型正确。", ""]
    for key in ("official", "cifar102", "H386", "common97", "persistent95"):
        row = joint[key]["six_view"]
        counts = "、".join(f"{k} {n}" for k, n in row["unique_correct"].items())
        parts.append(f"- {SPLITS[key]}：仍全错 {row['all_wrong']}/{row['n']}，"
                     f"上限 {row['oracle_accuracy']:.2%}。独对：{counts}。")
    return parts


def markdown(models, pairs, joint):
    parts = ["# 已锁定模型 · 自然分布偏移复测", "",
             "仅本地评估，**不是 Kaggle 私榜**。A0 为历史权重，仅作参照；A→B 与 C→D 是各自的增强对照。"
             "尚无锁定评估的组不列分数。历史难例、共同错和普通图均来自去重官方集，不可与其相加。"
             "共同错 = 39 份历史预测全错；仍全错 = 再排除后来有成功记录的 #716 和 #1148。", "",
             "[困难样本及共同错误图册](hard_gallery.html) · [完整矩阵、配对统计、原始计时](comparison.json)", "",
             "| 组别 | 最佳 / 已训 / 上限 | 停止原因 | 参数 | 训练秒 | 单 / 六 μs 每图 | 10.2 六视图距 88 / 90 / 92 / 95% 还差几张 |",
             "|---|---:|---|---:|---:|---:|---:|"]
    for arm, row in models.items():
        speed = " / ".join(f"{row['speed'][v]['median_us_per_image']:.2f}" for v in VIEWS)
        score = row["scores"]["cifar102"]["six_view"]
        gaps = " / ".join(str(max(0, (n*score['n']+99)//100 - score['top1'])) for n in (88, 90, 92, 95))
        done = row.get("completed_epochs", row["epochs"])
        reason = "验证早停" if row.get("stop_reason") == "early_stopping" else "达到上限"
        parts.append(f"| [{arm} · {ARMS[arm]}]({arm}/evaluation/summary.json) | {row['selected_epoch']} / "
                     f"{done} / {row['epochs']} | {reason} | {row['parameters']:,} | "
                     f"{row['train_seconds']:.1f} | {speed} | {gaps} |")
    if any(row.get("early_stopping") for row in models.values()):
        parts += ["", "配对组使用相同的训练上限和停止规则。若实际轮数不同，差值反映含早停的整套策略，"
                  "不是固定训练步数下增强的独立效应。报告使用开发集锁定的最佳轮，而非停训时的末轮。"]
        for arm, row in models.items():
            if row.get("eligible_epochs"):
                checks = "、".join(map(str, row["eligible_epochs"]))
                parts.append(f"\n- {arm} 可选权重轮次：{checks}；停止时连续未达提升阈值 {row['stale_checks']} 次。")
    parts += ["", "推理按 GPU 常驻已归一化 256 张，混合精度含 argmax，预热 5 次后 20 次 CUDA 计时中位数。"
              "训练秒数为各自训练日志累计；A0 沿用旧日志。", "",
              "## 各组准确率与双向混淆（张）", "",
              "| 样本 | 模型 | 视图 | 正确 / 总数 | Top-1 | Top-2 | Top-3 | Top-5 | 汽车↔卡车 | 飞机↔船 | 猫↔狗 |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key, label in SPLITS.items():
        for arm, row in models.items():
            for view, desc in VIEW_NAMES.items():
                s = row["scores"][key][view]
                rates = " | ".join(f"{s[f'top{k}']/s['n']:.2%}" for k in (1, 2, 3, 5))
                counts = " | ".join(map(str, s["confusions_both_ways"].values()))
                parts.append(f"| {label} | {arm} | {desc} | {s['top1']} / {s['n']} | {rates} | {counts} |")
    parts += ["", "## 六视图：逐图改判与错误互补", "",
              "差值按左减右，φ 为错误指示变量相关系数。上限为若知道真值、每图任选其一的理论结果，不能部署。"
              "p 是未校正多重比较的双侧精确 McNemar；单种子不能量化训练方差。单视图配对也保存在 JSON。", "",
              "| 对比 | 样本 | 改对 | 误伤 | 净增 | Δ pp | p | 共同错 | φ | 上限 |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for label, pair in pairs.items():
        for key in ("validation", "heldout", "official", "ordinary", "H386", "cifar102"):
            s = pair[key]["six_view"]
            parts.append(f"| {label} | {SPLITS[key]} | {s['fixes']} | {s['breaks']} | {s['net']:+} | "
                         f"{s['delta_pp']:+.3f} | {s['exact_p']:.3g} | {s['both_wrong']} | "
                         f"{shown(s['error_phi'])} | {s['oracle_accuracy']:.2%} |")
    parts += ["", "## 表征与迁移", "",
              "CKA 比较同一随机留出集上单视图分类器输入的线性核对齐程度；类内 CKA 先按真类移除各自类均值，仅事后诊断。"
              "数值低仅说明表示不同，并非更优。"
              "迁移比仅在官方有正增益时给出；分母接近零时不稳定。跨架构的训练时长、优化和正则不同，不能归因于双分支本身。", "",
              "| 对比 | 线性 CKA | 类内 CKA | 官方 Δ pp | 10.2 Δ pp | 迁移比 |",
              "|---|---:|---:|---:|---:|---:|"]
    for label, row in pairs.items():
        s = row["cifar102"]["six_view"]
        parts.append(f"| {label} | {shown(row['heldout_single_cka'])} | {shown(row['heldout_within_class_cka'])} "
                     f"| {row['official']['six_view']['delta_pp']:+.3f} "
                     f"| {s['delta_pp']:+.3f} | {shown(s['transfer_ratio'], '.1%')} |")
    if "interaction" in joint["official"]["six_view"]:
        parts += ["", "## 增强增益差 (D−C)−(B−A)", "",
                  "六视图；括号为同图差分均值的 95% 正态近似区间，仅反映图片抽样，不是架构因果效应。", ""]
        for key in ("validation", "heldout", "official", "cifar102"):
            s = joint[key]["six_view"]["interaction"]
            lo, hi = s["image_normal_95_pp"]
            parts.append(f"- {SPLITS[key]}：{s['delta_pp']:+.3f} pp [{lo:+.3f}, {hi:+.3f}]")
    parts.extend(["", *findings(models, pairs, joint)])
    return "\n".join(parts) + "\n"


def matrix_controls(models):
    """Embed aggregate matrices only; never export external per-example labels."""
    values = {arm: row["scores"] for arm, row in models.items()}
    return """<details><summary>查看准确率、逐类召回与混淆矩阵</summary>
<section><label>模型 <select id="arm"></select></label>
<label>评估集 <select id="split"></select></label>
<label>视图 <select id="view"><option value="six_view">六视图</option><option value="single_view">单视图</option></select></label>
<p id="summary"></p><div style="overflow:auto"><table id="matrix"></table></div>
<small>行是真类，列是预测。绿色为正确，橙色为错误，深浅按该行比例映射；右列为召回率。下方图册固定为官方 H386 六视图。</small>
</section></details><script>
const scores=""" + json.dumps(values, allow_nan=False) + """, classes=""" + json.dumps(NAMES) + """,
      splits=""" + json.dumps(SPLITS) + """;
const arm=document.querySelector('#arm'), split=document.querySelector('#split'), view=document.querySelector('#view');
for(const id of Object.keys(scores))arm.add(new Option(id,id));
for(const [id,name] of Object.entries(splits))split.add(new Option(name,id));
split.value='cifar102';
function updateMatrix(){
  const s=scores[arm.value][split.value][view.value], matrix=document.querySelector('#matrix');
  document.querySelector('#summary').textContent=s.top1+' / '+s.n+' 正确　'+[1,2,3,5].map(k=>
    'Top-'+k+'　'+(100*s['top'+k]/s.n).toFixed(2)+'%').join('　');
  matrix.replaceChildren();
  const head=matrix.insertRow();
  for(const name of ['真类 / 预测',...classes,'召回'])head.insertCell().textContent=name;
  s.confusion.forEach((counts,i)=>{
    const tr=matrix.insertRow(), n=counts.reduce((a,b)=>a+b,0);
    tr.insertCell().textContent=classes[i];
    counts.forEach((count,j)=>{
      const cell=tr.insertCell(), intensity=Math.min(.6, Math.sqrt(count/(n||1))*(i===j ? .42 : 1.5));
      cell.textContent=count;
      cell.style.backgroundColor='rgba('+(i===j?'39,171,130':'233,114,56')+','+intensity+')';
    });
    tr.insertCell().textContent=n?(100*counts[i]/n).toFixed(2)+'%':'—';
  });
}
for(const control of [arm,split,view])control.addEventListener('change',updateMatrix);
updateMatrix();
</script>"""


def gallery(cache, images, y, masks, models=None):
    pred = {arm: val["predictions"]["official"]["six_view"] for arm, val in cache.items()}
    cards = []
    for i in masks["H386"].nonzero().flatten().tolist():
        buf = BytesIO()
        Image.fromarray(images[i].permute(1, 2, 0).numpy()).save(buf, format="PNG")
        data = b64encode(buf.getvalue()).decode("ascii")
        tags, results = [], []
        if masks["common97"][i]:
            tags.append("common")
        if masks["persistent95"][i]:
            tags.append("persistent")
        correct = []
        for arm, p in pred.items():
            hit = bool(p[i] == y[i])
            if hit:
                correct.append(arm)
            mark = "✓" if hit else "×"
            results.append(f'<span class="{"yes" if hit else "no"}">{arm} {mark} {NAMES[p[i]]}</span>')
        if not correct:
            tags.append("miss")
        if "common" in tags and correct:
            tags.append("rescue")
        if "A0" in correct and len(correct) < len(pred):
            tags.append("harm")
        badge = "旧记录全错 95" if "persistent" in tags else "共同 97" if "common" in tags else "H386"
        card = (f'<article data-group="{" ".join(tags)}"><img alt="官方 #{i}" src="data:image/png;base64,{data}">'
                f'<div><b>#{i} · {NAMES[y[i]]}</b><small>{badge}</small><div>{"".join(results)}</div></div></article>')
        cards.append((("rescue" not in tags, "common" not in tags, i), card))
    return """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>H386 · 共同错误复测</title>
<style>
body{font:15px/1.6 system-ui,sans-serif;color:#172d3d;background:#f4f6f6;margin:auto;padding:3vw;max-width:1480px}
h1{font-size:clamp(25px,3vw,42px);letter-spacing:-1px;margin:.25em 0}header{max-width:920px}
details{background:white;padding:14px;border:1px solid #d7e1df;border-radius:8px;max-width:1050px}
summary{cursor:pointer;font-weight:600}section{padding-top:14px}label{display:inline-block;margin:4px 16px 4px 0}
table{border-collapse:collapse;width:100%;white-space:nowrap;text-align:right;font-variant-numeric:tabular-nums}
td{border:1px solid #e1e8e5;padding:5px 8px}tr:first-child,td:first-child{font-weight:600;background:#f4f6f6}
nav{position:sticky;top:0;background:#f4f6f6ed;padding:12px 0}select{padding:8px;font:inherit;border-radius:5px}
main{display:grid;gap:12px;grid-template-columns:repeat(auto-fill,minmax(min(330px,100%),1fr))}
article{background:white;border:1px solid #d7e1df;padding:12px;display:flex;gap:14px;border-radius:8px}
article[hidden]{display:none}img{height:96px;width:96px;image-rendering:pixelated}
small{color:#60757e;padding-left:10px}span{display:inline-block;border-radius:4px;font-size:13px;
padding:1px 6px;margin:4px 4px 0 0}.yes{color:#006546;background:#dcf6eb}.no{color:#983b23;background:#fcece4}
</style><header>独立诊断　/　官方 CIFAR-10　/　六视图
<h1>历史难例中，哪些图第一次判对？</h1>
<p>编号是去重后官方集行号，与竞赛图片无关。粗体为真类，✓ 为正确。39 份历史预测共同错 97 张，
后续研究曾救回其中 2 张，其余 95 张单独标记。难例由旧模型错误选出，不能代表整体。</p>
<p>""" + "　".join(f"{arm} {ARMS[arm]}" for arm in pred) + "</p></header>" + (matrix_controls(models) if models else "") + """
<nav><select aria-label="筛选图册" id="filter"><option value="">全部 H386</option>
<option value="common">历史共同错 97</option><option value="persistent">后续仍错 95</option>
<option value="rescue">共同错中本次判对</option><option value="harm">A0 正确但有新模型误伤</option>
<option value="miss">本次模型仍全部错</option></select>　<strong id="count">386</strong> 张</nav>
<main>""" + "".join(card for _, card in sorted(cards)) + """</main>
<script>
document.querySelector('#filter').addEventListener('change',function(){
  let count=0;
  for(const card of document.querySelectorAll('article')){
    card.hidden=!!this.value&&!card.dataset.group.split(' ').includes(this.value);
    if(!card.hidden)count++;
  }
  document.querySelector('#count').textContent=count;
});
</script></html>"""


def publish(path, contents):
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as f:
        f.write(contents)
    Path(f.name).replace(path)


def compare(root, models, cache, data, masks, history):
    pairs, joint = analysis(cache, data, masks)
    x, y = data["official"]
    historical = {}
    for arm, saved in cache.items():
        p = saved["predictions"]["official"]["six_view"]
        historical[arm] = dict(
            vs_accuracy=pair_metrics(history["accuracy"], p, y),
            corrected_common97=(masks["common97"] & (p == y)).nonzero().flatten().tolist(),
            corrected_persistent95=(masks["persistent95"] & (p == y)).nonzero().flatten().tolist(),
        )
    write_report(root / "comparison.json", dict(models=models, pairs=pairs, joint=joint, historical=historical))
    publish(root / "comparison.md", markdown(models, pairs, joint))
    publish(root / "hard_gallery.html", gallery(cache, x, y, masks, models))
