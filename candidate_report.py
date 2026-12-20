"""Verify exported decisions and generate an offline report from locked results."""
import argparse
import csv
import json
from pathlib import Path

import torch

from candidate_metrics import evaluate
from train_accuracy import read_json, sha256


def verify_csv(path, expected, k, cutoff, saved=None):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    def column(key, cast=int):
        return torch.tensor([cast(row[key]) for row in rows])

    ids, y = column("id"), column("truth")
    cand = torch.stack([column(f"candidate_{i}") for i in range(1, k+1)], 1)
    scores = torch.stack([column(f"score_{i}", float) for i in range(1, k+1)], 1)
    direct = cand.gather(1, scores.argmax(1, keepdim=True)).flatten()
    base = cand[:, 0]
    gate = column("margin", float) <= cutoff
    gated = torch.where(gate, direct, base)
    if (not torch.equal(base, column("baseline")) or not torch.equal(direct, column("direct"))
            or not torch.equal(gated, column("gated")) or not torch.equal(gate.long(), column("gate"))
            or len(ids.unique()) != len(ids)):
        raise ValueError(f"Decision replay failed: {path}")
    hard = column("hard").bool() if "hard" in rows[0] else None
    if saved is not None:
        z = saved["logits"]
        if (saved["ids"] != ids.tolist() or not torch.equal(saved["scores"][k], scores)
                or not torch.equal(z.argsort(dim=1, descending=True, stable=True)[:, :k], cand)
                or evaluate(ids.tolist(), y, z, scores, gate, hard, k, None) != expected):
            raise ValueError(f"Archived scores or metrics changed: {path}")
    for method, pred in [("baseline", base), ("direct", direct), ("gated", gated)]:
        cm = torch.bincount(10 * y + pred, minlength=100).reshape(10, 10)
        if cm.tolist() != expected["all"][method]["confusion"]:
            raise ValueError(f"Confusion mismatch: {path}")


def build(run):
    lock, dev, test, timing = [read_json(run / (name + ".json"))
                               for name in ("lock", "development", "evaluation", "latency")]
    gates = read_json(run / "active_gates.json")["gates"]
    if test["lock_sha256"] != sha256(run / "lock.json") or test["gates_sha256"] != sha256(run / "active_gates.json"):
        raise ValueError("Wrong evaluation lock")
    report = {}
    for split in ("dev", "heldout", "official", "oof_fit"):
        saved = None
        if split in ("heldout", "official"):
            saved = torch.load(run / f"{split}_outputs.pt", weights_only=True)
        report[split] = {}
        for row in lock["heads"]:
            k = str(row["k"])
            result = dev[k][split] if saved is None else test[split]["results"][k]
            folder = run / f"top{k}" / lock["objective"]
            verify_csv(folder / f"{split}.csv", result, int(k), gates[k]["cutoff"], saved)
            report[split][k] = result
    data = dict(report=report, timing=timing["timing"], loss=lock["objective"], gates=gates)
    (run / "report.html").write_text(HTML.replace("__DATA__", json.dumps(data, allow_nan=False)), encoding="utf-8")
    print("Verified all 12 prediction tables and exported", run / "report.html")


HTML = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>候选重排实验 · 94/386 基线</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f6f6f2;color:#172d34;font:15px/1.6 system-ui,sans-serif}
main{max-width:1180px;margin:auto;padding:26px 4% 70px}h1{font-size:30px;line-height:1.3}h2{font-size:19px;margin:25px 0 9px}
header{border-top:5px solid #117262;padding-top:16px}p{max-width:880px}small{color:#44626b}
nav{display:flex;align-items:center;flex-wrap:wrap;gap:10px}select{font:inherit;padding:7px;background:white;border:1px solid #9ab0ac;border-radius:6px}
.scroll{overflow:auto}table{min-width:700px;width:100%;border-collapse:collapse;background:white;font-variant-numeric:tabular-nums}
th,td{white-space:nowrap;text-align:right;padding:7px 10px;border-bottom:1px solid #e1e7e4}
th{color:#385863;background:#edf1ef;font-size:13px}th:first-child,td:first-child{text-align:left}
.sel td{background:#dcf1ea}b{color:#0d6253}strong{color:#963819}a{color:#116754}
</style><main><header><small>CIFAR-10　/　冻结网络　/　候选交互</small>
<h1>重新打分，能否纠正第一名？</h1>
<p>原分类器与 BN 统计全程冻结。开发集选择联合损失，三个独立头各 16,037 个参数。开发集允许关闭门控时，三个头的最优策略都是保留基线。下表的门控是额外比较的非零阈值，不是上线建议。</p>
<nav><select id="set"><option value="official">去重官方测试 · 9,846</option><option value="heldout">随机留出 · 2,500</option><option value="dev">开发验证 · 2,500</option><option value="oof_fit">折外特征上的拟合 · 45,000</option></select>
<select id="group"><option value="hard">固定难例</option><option value="all">全部</option><option value="ordinary">其余图片</option></select></nav>
<p id="note"></p></header>
<h2>候选覆盖和净纠错</h2><div id="summary" class="scroll"></div>
<p><small>上限 = 真类包含在候选集的比例；条件准确率只在候选包含真类时计算。差距单位为百分点。改对、改错均相对同一冻结基线。</small></p>
<nav><select id="k"><option>2</option><option>3</option><option>5</option></select>
<select id="mode"><option value="direct">直接重排</option><option value="gated">门控重排</option><option value="baseline">冻结基线</option></select><a id="csv">逐图 CSV</a></nav>
<h2>原始排名 → 第一名</h2><div class="scroll" id="ranks"></div>
<small>原排第一行表示保留率。排名超过 K 的真类不可能被选中。</small>
<h2>混淆矩阵与类别召回率</h2><div class="scroll" id="cm"></div>
<small>行是真实类别，列是输出类别。绿色为判对，橙色为错判。颜色深度按该行占比计算。</small>
<h2>RTX 5080 Laptop · 每张耗时</h2><div class="scroll" id="speed"></div>
<p><small>每批 512 张，GPU 常驻输入，5 次预热后交错测量 30 次，批次中位耗时除以 512。含六视图、特征构建和输出；门控在算完分数后决定是否采纳。</small></p></main>
<script>
const d=__DATA__,el=id=>document.getElementById(id),pct=x=>x==null?'—':(x*100).toFixed(2)+'%',sign=n=>n>0?'+'+n:n;
const names='飞机 汽车 鸟 猫 鹿 狗 蛙 马 船 卡车'.split(' '), ks=['2','3','5'];
const table=(h,rows)=>'<table><thead><tr>'+h.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+rows.join('')+'</tbody></table>';
const row=(vals,active=false)=>'<tr class="'+(active?'sel':'')+'">'+vals.map(v=>'<td>'+v+'</td>').join('')+'</tr>';
function draw(){
 const set=el('set').value,k=el('k').value,mode=el('mode').value;
 if(set==='oof_fit')el('group').value='all';el('group').disabled=set==='oof_fit';
 const g=el('group').value, branch=d.report[set],r=branch[k][g],base=r.baseline,m=r[mode];
 el('note').innerHTML='<b>基线 '+base.correct+'/'+r.n+' · '+pct(base.accuracy)+'</b>　'+
 ({official:'386 张由历史模型的错误筛出，仅作诊断，不是独立测试或私榜。',dev:'108 张由旧开发面板预先固定；开发集用于选模。',heldout:'85 张为原有留出难例；本轮锁定后才评估。',oof_fit:'分类器没有见过对应图，但重排头见过监督，不能用作泛化成绩。'})[set];
 let rows=[];
 for(const j of ks) for(const a of ['direct','gated']){
 const b=branch[j][g],v=b[a];rows.push(row(['Top-'+j+(a==='direct'?' 直接':' 门控 ≤ '+d.gates[j].cutoff),v.correct,pct(v.accuracy),pct(b.candidate_recall),v.gap_pp.toFixed(2),pct(v.conditional_accuracy),v.fixes,v.breaks,sign(v.net),v.paired_exact_p.toFixed(3)],j===k&&a===mode));}
 el('summary').innerHTML=table(['方法','答对','Top-1','上限','差距','条件准确率','改对','改错','净增','配对 p'],rows);
 el('csv').href='top'+k+'/'+d.loss+'/'+set+'.csv';
 el('ranks').innerHTML=table(['原始名次','样本数','最终答对','保留 / 提升率'],Object.entries(m.by_rank).map(([j,a])=>row([j,a.n,a.correct,pct(a.rate)])));
 el('cm').innerHTML=table(['真类 / 预测',...names,'召回','基线召回'],m.confusion.map((line,i)=>{
 const n=line.reduce((a,b)=>a+b,0);return '<tr><td>'+names[i]+'</td>'+line.map((v,j)=>'<td style="background:rgba('+(i===j?'47,166,137,':'228,115,72,')+(.56*Math.sqrt(v/(n||1)))+')">'+v+'</td>').join('')+'<td>'+pct(Object.values(m.recall)[i])+'</td><td>'+pct(Object.values(base.recall)[i])+'</td></tr>'}));
}
el('speed').innerHTML=table(['方法','批次 ms','每图 μs','增量 μs','相对增量'],Object.entries(d.timing).map(([n,v])=>row([n,v.batch_ms.toFixed(3),v.us_per_image.toFixed(2),v.extra_us.toFixed(2),v.overhead_pct.toFixed(2)+'%'])));
for(const e of document.querySelectorAll('select'))e.onchange=draw;draw();
</script></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    build(parser.parse_args().run)
