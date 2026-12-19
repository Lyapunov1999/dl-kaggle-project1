"""Build a self-contained review board for the fixed training and unseen cohorts."""

import argparse
import base64
import csv
import io
import json
from pathlib import Path

import torch
from PIL import Image

from accuracy_data import load_data
from external_shift import independent_images
from frozen_hard import HISTORY
from predict import TestImages, cifar_pixels, read_template
from train_accuracy import read_json


def records(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def png(pixels):
    stream = io.BytesIO()
    Image.fromarray(pixels.permute(1, 2, 0).numpy()).save(stream, format="PNG")
    return base64.b64encode(stream.getvalue()).decode("ascii")


def build(primary, other, fresh=None):
    torch.set_num_threads(8)
    train, val, held, manifest = load_data(cache_path="outputs/accuracy_pixels.pt")
    test = TestImages("test_images", transform=cifar_pixels)
    positions = dict(zip(test.ids, range(len(test)), strict=True))
    comp = torch.stack([test[positions[i]] for i, _ in read_template("sample_submission.csv")[1]])
    official, labels, _, audit, _ = independent_images(
        None, torch.cat([train[0], val[0], held[0]]), comp, "cuda")
    for run in filter(None, (primary, other, fresh)):
        recorded = read_json(run / "independent/summary.json")["official_source"]
        if recorded["retained_pixels_sha256"] != audit["retained_pixels_sha256"]:
            raise ValueError("Official images no longer align")
    groups = []
    for name, images, truth, index in (
        ("official", official, labels, range(len(labels))),
        ("heldout", held[0], held[1], {i: j for j, i in enumerate(manifest["test_ids"])}),
        ("training", None, None, None),
    ):
        training = name == "training"
        path = "train_review.csv" if training else f"independent/{name}_hard.csv"
        keys = ["control", "rarity", "oof"] if training else list(HISTORY)
        new = "new_prediction" if training else "trial"
        second = {int(r["id"]): r for r in records(other / path)}
        third = {int(r["id"]): r for r in records(fresh / path)} if fresh else None
        items = []
        for r in records(primary / path):
            ident, label = int(r["id"]), int(r["true_label"])
            if training and int(r["clean_misses"]) == 0:
                continue
            if r["true_label"] != second[ident]["true_label"] or (third and r["true_label"] != third[ident]["true_label"]):
                raise ValueError("Label mismatch")
            if training:
                data = base64.b64encode((Path("train_images") / f"train_{ident:05d}.png").read_bytes()).decode()
            else:
                if truth[index[ident]].item() != label:
                    raise ValueError("Image mapping mismatch")
                data = png(images[index[ident]])
            votes = [int(r[k]) for k in keys]
            items.append(dict(id=ident, label=label, png=data, votes=votes, misses=len(keys) - votes.count(label),
                              a=int(r[new]), b=int(second[ident][new]), c=int(third[ident][new]) if third else None,
                              weight=float(r.get("weight", 0))))
        items.sort(key=lambda x: (-x["misses"], x["id"]))
        groups.append(dict(keys=keys, items=items))
    return groups


PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>固定难例复核</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#172d3d;background:#f4f6f8;font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif}
main,header>div{max-width:1370px;margin:auto;padding:22px 4%}header{background:#153447;color:white}
h1{font-size:26px;margin:0}header p{color:#c9dce4;margin:5px 0 12px}
button,select,input{padding:7px 12px;border-radius:8px;background:white;color:#163143;border:1px solid #ccd7db;font:inherit}
button,select,label{cursor:pointer}button:hover,button:focus-visible{outline:2px solid #379f92}
nav,.bar{display:flex;align-items:center;flex-wrap:wrap;gap:10px}nav button{background:transparent;color:white}
nav button.active{background:#95e3ce;color:#102e32;border-color:transparent}
#grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(164px,1fr));gap:14px;margin-top:18px}
.card{padding:0;text-align:left;overflow:hidden}.card div{padding:10px 12px}.yes{color:#087356}.no{color:#ac422a}
img{width:100%;image-rendering:pixelated;display:block}dialog{width:min(575px,96%);border:0;border-radius:12px}
dialog::backdrop{background:#001426aa}dialog img{width:48%;float:left;margin-right:16px}
#count{font-weight:600}small{color:#536d7d}#details{font-size:14px}#close{float:right}
@media(max-width:500px){#grid{grid-template-columns:1fr 1fr}dialog img{float:none;margin:auto}}
</style><header><div><h1>固定难例复核</h1><p id="description">比较历史模型、A 加权续训和 B 变化增强。所有图片均有已知标签；不含竞赛图片。</p>
<nav id="tabs"></nav></div></header><main><div class="bar"><select id="category" aria-label="真实类别"></select>
<input type="search" id="key" placeholder="查找 ID" size="12">
<label><input type="checkbox" id="miss"> 历史模型全部答错</label>
<select id="outcome" aria-label="结果"><option>全部结果</option><option>新模型全错</option><option>至少一个新模型答对</option><option>新模型答案不同</option></select>
<button id="reset">重置</button></div><p id="note"></p><div id="count"></div><div id="grid"></div></main>
<dialog id="viewer"><button id="close">关闭</button><h3 id="title"></h3><img id="zoom" alt="样本放大"><div id="details"></div></dialog>
<script>
const groups=__GROUPS__,names=['飞机','汽车','鸟','猫','鹿','狗','蛙','马','船','卡车'],el=id=>document.getElementById(id);
let tab=0;
const keys=groups[0].items[0].c===null?['a','b']:['a','b','c'];
if(keys.length===3)el('description').textContent='比较历史模型、A 加权续训、B 易混类别与变化增强、C 从头训练。均有已知标签；不含竞赛图。';
function decisions(x,sep){return keys.map(k=>k.toUpperCase()+' '+label(x,x[k])).join(sep)}
function label(x,v){return '<b class="'+(x.label===v?'yes':'no')+'">'+names[v]+(x.label===v?' ✓':' ×')+'</b>'}
function show(x){
 el('title').textContent='#'+x.id+' · 真实类别：'+names[x.label];el('zoom').src='data:image/png;base64,'+x.png;
 el('details').innerHTML=groups[tab].keys.map((k,i)=>k+'　'+label(x,x.votes[i])).join('<br>')+
 '<br>'+decisions(x,'<br>')+(x.weight?'<br>目标权重 '+x.weight.toFixed(2):'');el('viewer').showModal()
}
function render(){
 const g=groups[tab],k=el('key').value.trim(),c=el('category').selectedIndex-1,o=el('outcome').selectedIndex;
 const rows=g.items.filter(x=>(!k||String(x.id)===k)&&(c<0||c===x.label)&&(!el('miss').checked||x.misses===g.keys.length)&&
 [true,keys.every(j=>x[j]!==x.label),keys.some(j=>x[j]===x.label),keys.some(j=>x[j]!==x.a)][o]);
 el('count').textContent='筛选 '+rows.length+' / '+g.items.length+' 张'+keys.map(j=>'　·　'+j.toUpperCase()+' 正确 '+rows.filter(x=>x[j]===x.label).length).join('');
 el('grid').replaceChildren(...rows.map(x=>{let b=document.createElement('button');b.className='card';
 b.innerHTML='<img loading="lazy" src="data:image/png;base64,'+x.png+'"><div><strong>#'+x.id+' · '+names[x.label]+'</strong><br><small>历史错判 '+x.misses+'/'+g.keys.length+'</small><br>'+decisions(x,'<br>')+'</div>';
 b.onclick=()=>show(x);return b}))
}
function select(t){
 tab=t;[...el('tabs').children].forEach((b,i)=>b.classList.toggle('active',i===t));
 el('note').textContent=['官方测试去重后按五个固定模型筛选，至少三个错。ID 为去重后行号。','随机留出集按相同五个模型筛选，至少三个错。ID 为课程训练编号。','三份同划分历史权重中至少一个模型错判的训练图片；此处不是独立评估。'][t]+' 点击卡片查看逐模型预测。';
 el('key').value='';el('miss').checked=false;el('category').selectedIndex=el('outcome').selectedIndex=0;render()
}
['独立难例','留出难例','训练错题'].forEach((name,i)=>{let b=document.createElement('button');b.textContent=name+' · '+groups[i].items.length;b.onclick=()=>select(i);el('tabs').append(b)});
['全部类别',...names].forEach(n=>el('category').add(new Option(n)));
for(const k of ['key','category','outcome','miss'])el(k).oninput=render;
el('close').onclick=()=>el('viewer').close();el('reset').onclick=()=>select(tab);select(0);
</script></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", required=True, type=Path)
    parser.add_argument("--other", required=True, type=Path)
    parser.add_argument("--fresh", type=Path)
    args = parser.parse_args()
    data = build(args.primary, args.other, args.fresh)
    (args.primary / "review.html").write_text(PAGE.replace("__GROUPS__", json.dumps(data)), encoding="utf-8")
    print([len(g["items"]) for g in data])
