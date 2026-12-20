"""Render the frozen 386 results with original embedded PNGs from the historical board."""
import argparse
import base64
import csv
import hashlib
import json
from pathlib import Path

from frozen_hard import LOCKED
from hard_specialist import ROOT


PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>386 张固定困难图 · 纠错复核</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f4ef;color:#132f36;font:15px/1.6 system-ui,sans-serif}
main{max-width:1280px;margin:auto;padding:18px 4%}h1{line-height:1.25;font-size:28px}p{max-width:940px}
section{display:grid;grid-template-columns:repeat(auto-fit,minmax(175px,1fr));gap:14px}
article{background:white;padding:12px;border-radius:8px;border:1px solid #ddd;max-width:290px}
nav{display:flex;flex-wrap:wrap;align-items:center;gap:10px;padding:15px 0;background:#f3f4ef;position:sticky;top:0}
img{width:100%;display:block;aspect-ratio:1;image-rendering:pixelated;margin:0 auto 8px}
select,input{font:inherit;padding:6px;border-radius:5px;border:1px solid #a3b1b0}
input{width:112px}span{float:right}.yes{color:#006550}.no{color:#a33a23}
small{color:#5c6770}table{font-variant-numeric:tabular-nums;border-collapse:collapse;width:min(100%,780px)}
td,th{text-align:left;border-bottom:1px solid #cbd4cf;padding:6px}strong{color:#006550}
</style><main>
<h1>386 张固定困难图 · 纠错复核</h1>
<p>每张图都曾被五个旧模型中的至少三个判错。编号是去重后官方测试集的行号，不是竞赛 ID。
盲测时先对 9,846 张统一预测，再统计这 386 张；条件复核则预先知道图片符合筛题条件，两者不能直接比较。</p>
<table><thead><tr><th>方法</th><th>困难图答对</th><th>全体准确率</th></tr></thead><tbody id="stats"></tbody></table>
<p>20% 分流：在全体中按第一名与第二名的分差从小到大取两成进行重排。条件复核：如果一个类别有至少三票，那么它在这份错题集上必错。排除它后再按八个模型的平均分排序。不能把这种排除规则套在未经筛选的图片上。</p>
<nav><select id="method"><option value="review_panel">条件复核 · 八模型</option><option value="review_M">条件复核 · M</option>
<option value="panel_20">盲测 · 八模型 20% 分流</option><option value="panel_all">盲测 · 全部重排</option>
<option value="M_20">盲测 · 单模型 20% 分流</option><option value="M">原模型 M</option></select>
<select id="filter"><option>仍然错</option><option>相对 M 改对</option><option>相对 M 改错</option><option>全部</option></select>
<select id="category"><option>全部类别</option></select><input id="key" placeholder="图片编号"><b id="count"></b></nav>
<section id="grid"></section></main><script>
const data=__DATA__,stats=__STATS__,names='飞机 汽车 鸟 猫 鹿 狗 蛙 马 船 卡车'.split(' '),el=id=>document.getElementById(id);
for(const n of names) el('category').add(new Option(n));
for(const [k,label] of [['M','原模型 M'],['M_20','单模型 20% 分流'],['panel_20','八模型 20% 分流'],
['panel_all','八模型全部重排'],['review_panel','条件复核 · 已知错题']]){
 const s=stats.blind[k],hits=data.filter(r=>r[k]===r.truth).length;
 el('stats').insertAdjacentHTML('beforeend','<tr><td>'+label+'</td><td>'+hits+' / '+data.length+'</td><td>'+
 (s?(100*s.overall/stats.n).toFixed(2)+'%':'不适用')+'</td></tr>');
}
function draw(){
 const k=el('method').value,f=el('filter').selectedIndex,c=el('category').selectedIndex-1;
 const rows=data.filter(r=>(c<0||c===r.truth)&&String(r.id).includes(el('key').value.trim())&&
 [r[k]!==r.truth,r.M!==r.truth&&r[k]===r.truth,r.M===r.truth&&r[k]!==r.truth,true][f]);
 el('count').textContent=rows.length+' 张';
 el('grid').innerHTML=rows.map(r=>{
 const show=(title,p)=>'<div>'+title+'<span class="'+(p===r.truth?'yes':'no')+'">'+names[p]+(p===r.truth?' ✓':' ×')+'</span></div>';
 return '<article><img loading="lazy" alt="样本 '+r.id+'" src="data:image/png;base64,'+r.png+'"><b>#'+r.id+' · 真类 '+names[r.truth]+
 '</b>'+show('原模型',r.M)+show('盲测 20% 分流',r.panel_20)+show('当前方法',r[k])+
 '<small>原评审错 '+r.misses+'/5 · '+(r.excluded<0?'无多数类':'多数类 '+names[r.excluded])+
 '<br>复核候选：'+[r.review_panel,r.review_second,r.review_third].map(i=>names[i]).join(' / ')+
 '<br>条件复核后真类排第 '+r.review_rank+'</small></article>';
 }).join('');
}
for(const id of ['method','filter','category','key'])el(id).oninput=draw;
draw();</script></html>"""


def build(run):
    html = (ROOT / "review.html").read_text(encoding="utf-8")
    groups, _ = json.JSONDecoder().raw_decode(html.split("const groups=", 1)[1])
    images = {r["id"]: r for r in groups[0]["items"]}
    with (run / "official.csv").open(newline="") as file:
        rows = [{k: int(v) for k, v in r.items()} for r in csv.DictReader(file)]
    digest = hashlib.sha256(",".join(str(i) for i in sorted(r["id"] for r in rows)).encode()).hexdigest()
    if (len(rows), digest) != LOCKED["official"]:
        raise ValueError("Hard IDs changed")
    for row in rows:
        item = images[row["id"]]
        if row["truth"] != item["label"]:
            raise ValueError("Wrong thumbnail index")
        base64.b64decode(item["png"], validate=True)
        row["png"] = item["png"]
    scores = json.loads((run / "results.json").read_text())["official"]
    page = PAGE.replace("__DATA__", json.dumps(rows)).replace("__STATS__", json.dumps(scores))
    (run / "review.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    build(parser.parse_args().run)
