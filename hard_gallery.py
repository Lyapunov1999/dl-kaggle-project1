"""Build an offline Chinese review gallery from hard_audit.py CSV files."""

import argparse
import base64
import csv
import json
import math
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent
MODELS = ("96", "96-small", "regmixup", "flip1409", "accuracy", "control", "rebalanced")


def training_gallery(source):
    items = []
    with source.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    for r in rows:
        if int(r["wrong_count"]) < 2:
            continue
        key = int(r["id"])
        filename = f"train_{key:05d}.png"
        if r["filename"] != filename:
            raise ValueError("Unexpected training filename")
        votes = [int(r[f"pred{epoch}"]) for epoch in (12, 15, 18)]
        truth = int(r["true_label"])
        wrong = sum(p != truth for p in votes)
        if wrong != int(r["wrong_count"]):
            raise ValueError("Unexpected training error count")
        items.append(dict(id=key, file=filename, votes=votes, truth=truth, trial=None,
                          wrong=wrong, priority=bool(int(r["extreme"])), weight=float(r["weight"]),
                          ranked=Counter(votes).most_common(), margin=float(r["last_margin"]),
                          png=base64.b64encode((ROOT / "train_images" / filename).read_bytes()).decode("ascii")))
    items.sort(key=lambda x: (-x["wrong"], x["margin"], x["id"]))
    return {"total": len(rows), "items": items}


def load_gallery(directory, labeled, *, consensus=False):
    source = directory / ("heldout.csv" if labeled else "competition.csv")
    images = ROOT / ("train_images" if labeled else "test_images")
    items, seen = [], set()
    with source.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
        if consensus:
            rows = sorted((r for r in rows if int(r["mode_votes"]) == 7),
                          key=lambda r: (float(r["mean_margin"]), int(r["id"])))[:50]
        for row in rows:
            image_id = int(row["id"])
            if image_id in seen:
                raise ValueError(f"{source}: duplicate ID {image_id}")
            seen.add(image_id)
            votes = [int(row[name]) for name in MODELS]
            trial = int(row["trial"]) if row.get("trial") else None
            truth = int(row["true_label"]) if labeled else None
            if any(n is not None and n not in range(10) for n in [*votes, trial, truth]):
                raise ValueError(f"{source}: invalid class at ID {image_id}")
            counts = Counter(votes)
            mode = int(row["mode_label"])
            if counts[mode] != max(counts.values()) or counts[mode] != int(row["mode_votes"]):
                raise ValueError(f"{source}: inconsistent votes at ID {image_id}")
            wrong = len(votes) - counts[truth] if labeled else None
            if labeled and wrong != int(row["wrong_count"]):
                raise ValueError(f"{source}: inconsistent error count at ID {image_id}")
            if (labeled and wrong < 4) or (not labeled and len(counts) == 1 and not consensus):
                continue
            filename = row["filename"]
            if Path(filename).name != filename or Path(filename).suffix.lower() != ".png":
                raise ValueError(f"{source}: unexpected filename {filename!r}")
            data = (images / filename).read_bytes()
            if not data.startswith(b"\x89PNG\r\n\x1a\n"):
                raise ValueError(f"Not a PNG: {filename}")
            margin, entropy = float(row["mean_margin"]), float(row["vote_entropy"])
            if not math.isfinite(margin) or not math.isfinite(entropy):
                raise ValueError(f"{source}: invalid uncertainty at ID {image_id}")
            order = sorted(counts, key=lambda label: (-counts[label], label != mode, label))
            items.append(dict(id=image_id, file=filename, votes=votes, trial=trial, truth=truth,
                              wrong=wrong, ranked=[[i, counts[i]] for i in order],
                              priority=wrong == 7 if labeled else counts[mode] <= 4,
                              margin=margin, entropy=entropy,
                              png=base64.b64encode(data).decode("ascii")))
    items.sort(key=lambda item: (-(item["wrong"] or 0), -item["entropy"], item["margin"], item["id"]))
    return {"total": len(seen), "items": items}


PAGE = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>困难样本图册 · Airbench</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f6f9;color:#172638;font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif}
main,header>div{max-width:1450px;margin:auto;padding:20px clamp(16px,4vw,58px)}
header{background:#142838;color:white}header>div{padding-top:26px;padding-bottom:0}
h1,h2,p{margin:0}h1{font-size:clamp(24px,3.2vw,35px);letter-spacing:.02em}h2{font-size:21px}
small{font:600 12px/1.6 ui-monospace,monospace;color:#91d7ca;letter-spacing:.1em}
header p{color:#becdd6;margin:5px 0 20px;font-size:14px}
button,select,input{font:inherit;color:inherit;border:1px solid #cbd6dd;background:white;padding:7px 12px;border-radius:7px}
button,select,label{cursor:pointer}button:hover,button:focus-visible{border-color:#177b76}
button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid #39b8ac;outline-offset:2px}
nav{display:flex;gap:22px}nav button{color:#bed0da;background:none;border:0;border-bottom:3px solid transparent;border-radius:0;font-weight:650;padding:10px 0}
nav button[aria-pressed=true]{border-color:#73ded1;color:white}
nav span{margin-left:6px;font:600 13px ui-monospace,monospace}
#summary{font-size:17px;font-weight:650}#caveat,.muted,footer{color:#56697b;font-size:14px}
.filters,.line{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
.filters{margin:18px 0 12px}.line{justify-content:space-between}.filters input[type=search]{width:150px}
.filters label{display:flex;align-items:center;gap:5px}
input[type=checkbox]{accent-color:#126b66;width:17px;height:17px}
#grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,177px),1fr));gap:15px;margin-top:14px}
.card{overflow:hidden;padding:0;display:flex;flex-direction:column;border-radius:10px;text-align:left;border-color:#dae1e8;box-shadow:0 2px 4px #14355606}
.card:hover{border-color:#177b76;box-shadow:0 3px 12px #12375215}
img{display:block;image-rendering:pixelated;width:100%;aspect-ratio:1}.copy{width:100%;padding:10px 12px 13px}
.copy strong{display:block;margin:6px 0 2px;font-size:17px}.copy .line{font:600 13px ui-monospace,monospace}
.warm,.cool{display:inline-block;font:600 12px system-ui;border-radius:5px;padding:3px 6px}.warm{background:#ffebdf;color:#983e14}.cool{background:#dcf4f1;color:#11645f}
#empty{padding:40px 0;text-align:center}footer{padding:20px 0}dialog{border:none;border-radius:14px;padding:20px;width:min(720px,95vw);background:white;color:inherit}
dialog::backdrop{background:#0d2335b8}.detail{display:grid;grid-template-columns:1fr 1fr;align-items:start;gap:20px;margin:15px 0}
.detail .line{font-size:14px;border-bottom:1px solid #e0e6e9;padding:5px 0}.detail img{border-radius:6px}
#file{overflow-wrap:anywhere;font:13px/2 ui-monospace,monospace}#details b{color:#146a64}
#details .trial{background:#ecf5f5;padding:6px;font-weight:650}button:disabled{opacity:.4;cursor:default}
@media(max-width:620px){#grid{grid-template-columns:repeat(2,minmax(0,1fr));gap:9px}.detail{grid-template-columns:1fr}.detail img{max-width:230px;margin:auto}.copy{padding:9px}.copy strong{font-size:15px}nav{gap:12px}nav button{font-size:14px}}
</style></head>
<body><header><div><small>AIRBENCH &nbsp; / &nbsp; CIFAR-10</small><h1>困难样本图册</h1>
<p>点击图片查看放大图与逐次预测。留出集、竞赛集用七个历史模型划分，新模型单独显示。</p>
<nav><button id="held" aria-pressed="true">留出集 · 反复错判<span></span></button>
<button id="comp" aria-pressed="false">竞赛集 · 预测分歧<span></span></button>
<button id="same" aria-pressed="false">竞赛集 · 一致但犹豫</button>
<button id="training" aria-pressed="false">训练集 · 折外错题</button></nav></div></header>
<main><p id="summary"></p><p id="caveat"></p>
<div class="filters">
<select id="category" aria-label="类别"></select>
<select id="guess" aria-label="任一历史模型预测"></select>
<input id="search" type="search" aria-label="查找图片" placeholder="ID 或文件名">
<label><input id="priority" type="checkbox"><span id="priorityLabel"></span></label>
<button id="reset">重置筛选</button></div>
<div class="line muted"><span id="counter" aria-live="polite"></span><span id="order"></span></div>
<div id="grid"></div><p id="empty" hidden>没有匹配的图片，请调整筛选条件。</p>
<button id="more" hidden style="margin:18px 0">加载更多</button>
<footer>图片均为原始 32 × 32 PNG，仅作像素放大。留出集与竞赛集的 ID 分别编号，不能跨数据集匹配。</footer>
</main>
<dialog id="viewer" aria-labelledby="title">
<div class="line"><h2 id="title"></h2><button id="close">关闭 ×</button></div>
<div class="detail"><div><img id="zoom" alt=""><div id="file"></div><p id="margin" class="muted"></p></div><div id="details"></div></div>
<div class="line"><button id="prev">← 上一张</button><span id="index"></span><button id="next">下一张 →</button></div>
</dialog>
<script>
const sets=__PAYLOAD__;
const names=['飞机','汽车','鸟','猫','鹿','狗','蛙','马','船','卡车'];
const models=['Airbench 96','96-small','RegMixup','交替翻转 1409','历史基线','整簇随机对照','低相似度重采样'];
const $=id=>document.getElementById(id);
let tab=0, shown=[], active=0, limit=100;
$('training').hidden=sets.length<4;
function choices(id,title){
  $(id).replaceChildren(new Option(title,''));
  names.forEach((n,i)=>$(id).add(new Option(n+' · '+i,i)));
}
function select(t){
  tab=t;
  $('held').setAttribute('aria-pressed',t===0);
  $('comp').setAttribute('aria-pressed',t===1);
  $('same').setAttribute('aria-pressed',t===2);
  $('training').setAttribute('aria-pressed',t===3);
  $('priority').parentElement.style.display=t===2?'none':'flex';
  const {items,total}=sets[t], high=items.filter(x=>x.priority).length;
  $('summary').textContent=t===0
    ? total+' 张留出图中，'+items.length+' 张至少被四个模型判错，其中 '+high+' 张七个模型全错。'
    : total+' 张竞赛图中，'+items.length+' 张存在预测分歧，其中 '+high+' 张最高票不超过四票。';
  $('caveat').textContent=t===0
    ? '真实类别来自课程标签。七个模型都判错，不代表它们都给出了同一个错误答案。'
    : '竞赛图没有真实标签。分歧只表示值得复核，不代表分类错误；一致预测也可能有误。';
  $('order').textContent=t===0?'按错判数、投票分歧从高到低排列':'按投票熵从高到低排列，同熵时优先显示置信差小的图片';
  $('priorityLabel').textContent=t===0?'仅看七个模型全错':'仅看最高票 ≤ 4 的图片';
  if(t===2){
    $('summary').textContent='七个模型判断一致，但平均置信差最小的 '+items.length+' 张竞赛图。';
    $('order').textContent='按前两类平均概率差从小到大排列';
    $('caveat').textContent='这是额外的人工复核清单，不是错误判定。即使一致且置信差较大，也可能全错。';
  }
  if(t===3){
    $('summary').textContent=total+' 张训练图中，'+items.length+' 张在三次折外预测中至少错了两次。';
    $('caveat').textContent='只用另外两折训练，在第 12、15、18 轮分别预测。权重是每次出现时的损失系数，按类别归一化。';
    $('order').textContent='按错判次数、末轮真实类别相对最强竞争类别的分差排列';
    $('priorityLabel').textContent='仅看连续大幅错判（未额外加权）';
  }
  choices('category',t===0||t===3?'全部真实类别':'全部最高票类别');
  choices('guess',t===3?'任一轮预测':'任一历史预测');
  reset();
}
function reset(){
  $('category').value=$('guess').value=$('search').value='';
  $('priority').checked=false;
  render();
}
function headline(x){
  if(x.truth!==null) return '真实：'+names[x.truth];
  const best=x.ranked.filter(p=>p[1]===x.ranked[0][1]);
  return (best.length>1?'并列：':'最高票：')+best.map(p=>names[p[0]]).join(' / ');
}
function render(more=false){
  if(more!==true)limit=100;
  const category=$('category').value, guess=$('guess').value, query=$('search').value.trim().toLowerCase();
  shown=sets[tab].items.filter(x=>
    (!category||(x.truth!==null ? x.truth===+category : x.ranked.some(p=>p[0]===+category&&p[1]===x.ranked[0][1])))&&
    (!guess||x.votes.includes(+guess))&&(!$('priority').checked||x.priority)&&
    (!query||(/^\d+$/.test(query)?x.id===+query:x.file.toLowerCase().includes(query))));
  $('counter').textContent='已显示 '+Math.min(limit,shown.length)+' 张 · 筛选匹配 '+shown.length+' 张';
  $('more').hidden=shown.length<=limit;
  $('empty').hidden=shown.length!==0;
  $('grid').replaceChildren(...shown.slice(0,limit).map((x,i)=>{
    const card=document.createElement('button');
    card.className='card';
    const badge=x.truth!==null?x.wrong+'/'+x.votes.length+' 错判':x.ranked.length+' 种预测';
    card.innerHTML='<img loading="lazy" alt="" src="data:image/png;base64,'+x.png+'">'+
      '<div class="copy"><div class="line">#'+x.id+' <span class="'+(tab===0?'warm':'cool')+'">'+badge+'</span></div>'+
      '<strong>'+headline(x)+'</strong><div class="muted">'+x.ranked.map(p=>names[p[0]]+' '+p[1]+'票').join(' · ')+'</div>'+
      (tab===3?'<div>权重 '+x.weight.toFixed(3)+'</div>':'')+
      (x.trial===null?'':'<div>新模型：'+names[x.trial]+(tab===0?(x.trial===x.truth?' ✓':' ×'):'')+'</div>')+'</div>';
    card.onclick=()=>show(i);
    return card;
  }));
}
function show(i){
  if(i<0||i>=shown.length)return;
  active=i;
  const x=shown[i];
  $('title').textContent='#'+x.id+'　'+headline(x);
  $('zoom').src='data:image/png;base64,'+x.png;
  $('zoom').alt=$('file').textContent=x.file;
  $('margin').textContent='七模型平均置信差 '+(x.margin*100).toFixed(1)+' 个百分点（各模型前两类概率之差的均值）。';
  if(tab===3)$('margin').textContent='末轮分差 '+x.margin.toFixed(2)+' · 训练权重 '+x.weight.toFixed(3);
  const row=(n,v,trial=false)=>'<div class="line'+(trial?' trial':'')+'"><span>'+n+'</span><b>'+
    names[v]+(x.truth!==null?(v===x.truth?' ✓':' ×'):'')+'</b></div>';
  $('details').innerHTML=x.votes.map((v,j)=>row(tab===3?'第 '+[12,15,18][j]+' 轮':models[j],v)).join('')+
    (x.trial===null?'':row('新模型（不计入投票）',x.trial,true))+
    (x.truth!==null?'':'<p class="muted">仅预测，真实类别未知。</p>');
  $('index').textContent=(i+1)+' / '+shown.length;
  $('prev').disabled=i===0;
  $('next').disabled=i===shown.length-1;
  if(!$('viewer').open)$('viewer').showModal();
}
$('held').onclick=()=>select(0);$('comp').onclick=()=>select(1);
$('same').onclick=()=>select(2);
$('training').onclick=()=>select(3);
$('more').onclick=()=>{limit+=100;render(true)};
$('reset').onclick=reset;
for(const id of ['category','guess','search','priority'])$(id).oninput=render;
$('close').onclick=()=>$('viewer').close();
$('prev').onclick=()=>show(active-1);$('next').onclick=()=>show(active+1);
$('viewer').onkeydown=e=>{if(e.key==='ArrowLeft')show(active-1);if(e.key==='ArrowRight')show(active+1)};
select(0);
</script></body></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.suffix.lower() != ".html":
        parser.error("--output must be an HTML file")
    sets = [load_gallery(args.input, labeled) for labeled in (True, False)]
    sets.append(load_gallery(args.input, False, consensus=True))
    training = args.input.parent / "training_difficulty.csv"
    if training.is_file():
        sets.append(training_gallery(training))
    payload = json.dumps(sets, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(PAGE.replace("__PAYLOAD__", payload), encoding="utf-8")
    print(args.output, "heldout / competition:", *(len(s["items"]) for s in sets))


if __name__ == "__main__":
    main()
