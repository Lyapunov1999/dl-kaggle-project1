"""Check row-level exports and build a self-contained, seed-aware comparison."""
import argparse
import csv
import json
from pathlib import Path

import torch

from residual_metrics import summarize
from residual_train import SEEDS
from train_accuracy import read_json, sha256


def build(run):
    result = read_json(run / "results.json")
    locked = read_json(run / "lock.json")
    if result["selection_sha256"] != sha256(run / "lock.json"):
        raise ValueError("Selection changed after testing")
    for key, info in locked["models"].items():
        if info["sha256"] != sha256(run / key / "model.pt"):
            raise ValueError(f"Changed checkpoint: {key}")
    scores = torch.load(run / "all_scores.pt", map_location="cpu", weights_only=True)
    for name, arms in scores.items():
        with (run / f"{name}.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        y = torch.tensor([int(r["truth"]) for r in rows])
        hard = torch.tensor([bool(int(r["hard"])) for r in rows])
        if len({r["id"] for r in rows}) != len(rows):
            raise ValueError("Duplicate ID")
        for arm, values in arms.items():
            for seed, z in zip(SEEDS, values, strict=True):
                col = f"{arm}_{seed}" if arm != "baseline" else arm
                if z.argmax(1).tolist() != [int(r[col]) for r in rows]:
                    raise ValueError(f"Unexpected predictions: {name} {col}")
                for subset, mask in [("all", None), ("hard", hard), ("ordinary", ~hard)]:
                    metrics = result[name][subset][arm]
                    expected = metrics if arm == "baseline" else metrics[str(seed)]
                    if summarize(y, arms["baseline"][0], z, mask) != expected:
                        raise ValueError(f"Changed report: {name} {col} {subset}")
    result["params"] = locked["models"][f"FT_{SEEDS[0]}"]["params"]
    payload = dict(results=result, lock=locked, timing=read_json(run / "timing.json"), seeds=SEEDS)
    (run / "report.html").write_text(PAGE.replace("__DATA__", json.dumps(payload, allow_nan=False)), encoding="utf-8")
    print("Verified per-seed predictions, masks and metrics for all splits.", run / "report.html")


PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>十类残差重排 · 三种子配对实验</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f5f6f2;color:#1b3237;font:15px/1.55 system-ui,sans-serif}
main{max-width:1180px;margin:auto;padding:26px 4% 60px}header{border-top:4px solid #166653;padding-top:14px}
h1{font-size:28px;line-height:1.35;margin:12px 0}h2{font-size:19px;margin:25px 0 9px}p{max-width:900px}
nav{display:flex;align-items:center;flex-wrap:wrap;gap:10px;padding:10px 0}
select{font:inherit;padding:6px 9px;border:1px solid #a5b5b2;background:white;border-radius:6px}
table{border-collapse:collapse;width:100%;white-space:nowrap;font-variant-numeric:tabular-nums;background:white}
th,td{padding:7px 10px;border-bottom:1px solid #dde6e3;text-align:right}
th{background:#e7efed;font-size:13px;color:#314f55}td:first-child,th:first-child{text-align:left}article{overflow:auto}
b,a{color:#0b6956}strong{color:#a13b28}small{color:#465e67}tr.hl{background:#ddf1eb}
</style><main><header><small>94 / 386 基线　·　单模型 Top-1　·　三个配对随机种子</small>
<h1>十类残差重排：哪些错误被纠正了？</h1>
<p>普通微调只更新原网络。A 冻结原网络，B 同时训练原网络和残差头。B₀ 为同一份 B 权重关闭残差后的输出，不是单独训练的模型。所有方法都从十类中选一个，不按难例身份改变预测。</p></header>
<nav><select id="data"><option value="official">去重官方测试</option><option value="heldout">随机留出</option><option value="development">固定开发验证</option></select>
<select id="slice"><option value="hard">固定难例</option><option value="ordinary">其余图片</option><option value="all">全部图片</option></select>
<select id="seed"><option value="mean">三个种子均值</option><option>1729</option><option>2843</option><option>3911</option></select>
<a id="export">逐图 CSV</a></nav>
<p id="note"></p><article id="top"></article><small>净增、改对和误伤都相对原模型。均值为各次独立预测结果的平均，不是投票或集成。</small>
<h2>覆盖和纠错</h2><article id="ranks"></article>
<small>覆盖率为各方法最终分数的 Top-K 覆盖率；纠错率为基线真类排名 2 至 K 的图片中，最终首选正确的比例。这些列只作分析，未限制输出。</small>
<h2>各类别召回率</h2><article id="recall"></article>
<h2>配对净收益 · 三个种子全部纳入</h2><article id="ci"></article>
<small>百分点。按图像和训练种子共同进行 10,000 次配对重采样；只有三个种子，区间是描述性的。开发集用于选参，历史困难集已反复诊断，不是新的独立测试。</small>
<nav><b>混淆矩阵</b><select id="method"><option value="B">B 联合训练</option><option value="A">A 冻结基座</option><option value="baseline">原模型</option><option value="FT">普通微调</option><option value="B0">B₀ 关闭残差</option></select></nav>
<article id="matrix"></article><small>行是真实类别，列是预测类别。颜色深度反映行内比例，数字为图片数。</small>
<h2>计算开销</h2><article id="cost"></article>
<small>训练为单次训练循环，不含已有 OOF 预计算和验证。GPU 常驻输入，批次 512，预热 5 次、交错测量 20 次；每图耗时为批次中位数除以 512。A、B 的部署参数不包含教师模型。</small>
</main><script>
const d=__DATA__,el=id=>document.getElementById(id),names='飞机 汽车 鸟 猫 鹿 狗 蛙 马 船 卡车'.split(' ');
const methods={baseline:'原模型',FT:'普通微调',A:'A 冻结基座',B:'B 联合训练',B0:'B₀ 关闭残差'},arms=Object.keys(methods);
const mean=a=>a.reduce((s,x)=>s+x,0)/a.length,pct=x=>x===null?'—':(100*x).toFixed(2)+'%',num=x=>Number.isInteger(x)?x:x.toFixed(2),signed=x=>x>0?'<b>+'+num(x)+'</b>':x<0?'<strong>'+num(x)+'</strong>':0;
const row=(a,hl=false)=>'<tr class="'+(hl?'hl':'')+'">'+a.map(x=>'<td>'+x+'</td>').join('')+'</tr>';
const table=(id,h,r)=>el(id).innerHTML='<table><thead><tr>'+h.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+r.join('')+'</tbody></table>';
function draw(){
 const split=el('data').value,group=el('slice').value,seed=el('seed').value,arm=el('method').value;
 const s=d.results[split][group],seeds=seed==='mean'?d.seeds:[seed],get=(a,fn)=>{const v=seeds.map(i=>fn(a==='baseline'?s.baseline:s[a][i]));return v[0]===null?null:mean(v)};
 el('note').textContent=s.baseline.n+' 张 · '+({official:'386 张历史难例由旧模型错误筛出，只在锁定后诊断。',heldout:'包含 85 张预先固定的留出难例。',development:'108 张开发难例用于选择残差系数。'})[split];el('export').href=split+'.csv';
 table('top',['方法','答对数','Top-1','改对','误伤','净增','最低召回'],arms.map(a=>row([methods[a],num(get(a,r=>r.correct)),pct(get(a,r=>r.accuracy)),num(get(a,r=>r.fixes)),num(get(a,r=>r.breaks)),signed(get(a,r=>r.net)),pct(get(a,r=>r.worst_recall))],a===arm)));
 table('ranks',['方法',...[2,3,5].flatMap(k=>['Top-'+k+' 覆盖','纠错率 (n='+s.baseline.topk[k].n+')'])],arms.map(a=>row([methods[a],...[2,3,5].flatMap(k=>[pct(get(a,r=>r.topk[k].final_coverage)),a==='baseline'?'—':pct(get(a,r=>r.topk[k].rate))])],a===arm)));
 table('recall',['真类',...arms.map(a=>methods[a])],names.map((n,j)=>row([n,...arms.map(a=>pct(get(a,r=>Object.values(r.recall)[j]))) ])));
 table('ci',['比较','1729','2843','3911','均值','标准差','95% 区间'],Object.entries(s.uncertainty).map(([k,v])=>row([k.includes('-')?k:k+' − 原模型',...v.seed_deltas_pp.map(x=>x.toFixed(3)),v.mean_delta_pp.toFixed(3),v.sd_pp.toFixed(3),v.ci95_pp.map(x=>x.toFixed(3)).join(' 至 ')])));
 table('matrix',['真类 / 预测',...names],names.map((n,i)=>{const c=names.map((_,j)=>get(arm,r=>r.confusion[i][j])),total=c.reduce((a,b)=>a+b,0);return '<tr><td>'+n+'</td>'+c.map((v,j)=>'<td style="background:rgba('+(i===j?'61,174,137,':'226,118,73,')+.6*Math.sqrt(v/(total||1))+')">'+num(v)+'</td>').join('')+'</tr>'}));
 table('cost',['方法','总参数','训练秒数','每图 μs','相对基线'],arms.slice(0,4).map(a=>row([methods[a],a==='baseline'?d.results.params:d.lock.models[a+'_'+seeds[0]].params,a==='baseline'?'—':mean(seeds.map(i=>d.lock.models[a+'_'+i].seconds)).toFixed(2),mean(seeds.map(i=>d.timing[i][a].us_per_image)).toFixed(2),mean(seeds.map(i=>d.timing[i][a].overhead_pct)).toFixed(2)+'%'])));
}
for(const s of document.querySelectorAll('select'))s.onchange=draw;draw();</script></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    build(args.run)
