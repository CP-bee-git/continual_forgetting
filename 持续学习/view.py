"""Bundle the archived and pilot matrices into one offline teaching page."""
import json
from pathlib import Path

here = Path(__file__).resolve().parent
data = {}
for name, folder in [
    ('ABC · 工况留出', 'pilot_ABC/condition_holdout'),
    ('BC · 工况留出', 'pilot_BC/condition_holdout'),
    ('BC · 同主题', 'pilot_BC/shared_topic'),
    ('ABCDEF · 工况留出 · 历史', 'history/condition_holdout'),
    ('ABCDEF · 同主题 · 历史', 'history/shared_topic'),
]:
    data[name] = json.loads((here / folder / 'matrices.json').read_text(encoding='utf8'))

html = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>持续学习 · 轴承诊断</title>
<style>
body{font:16px/1.7 system-ui,'Microsoft YaHei',sans-serif;background:#f3f6fa;color:#132d42;margin:0}
main{max-width:1040px;margin:4vh auto;padding:0 4%}header{color:#106d66;font-weight:700;letter-spacing:.12em}
h1{font-size:clamp(22px,4vw,36px);margin:6px 0}p{margin:8px 0 18px}
select{font:inherit;padding:7px;background:white;color:inherit;border:1px solid #bbced9;border-radius:6px;max-width:100%}
nav{display:flex;flex-wrap:wrap;gap:10px}section{margin:22px 0;background:white;padding:18px;border-radius:12px;overflow:auto}
table{border-collapse:separate;border-spacing:4px;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:9px 12px;text-align:center;white-space:nowrap;border-radius:4px}th{font-size:14px}
td{background:#f0f5fa} .diag{box-shadow:inset 0 0 0 2px #bd7400} .muted{color:#617589;font-size:14px}
strong{color:#006e64}h2{font-size:18px;margin:0 0 12px}#hint{border-left:3px solid #187c77;padding:5px 12px;margin-top:14px}
</style><main><header>WDCNN　/　跨域轴承诊断</header>
<h1>学完新域后，还记得多少？</h1>
<p>每行代表一次训练结束，每列代表一个测试域。先沿对角线看学新域的能力，再沿列往下看旧知识的变化。</p>
<nav><select id="exp" aria-label="实验"></select><select id="metric" aria-label="指标"><option value="macro_f1">Macro-F1</option><option value="accuracy">准确率</option></select>
<select id="seed" aria-label="种子"><option value="">三个种子均值</option><option>2026</option><option>2027</option><option>2028</option></select></nav>
<section><h2>方法对比</h2><table id="summary"></table>
<div class="muted">百分制。旧域均值不含最后一个域。AF 越低越好，按每个种子先求历史峰值遗忘，再取均值。负数表示超越先前峰值。</div></section>
<nav><select id="method" aria-label="方法"></select><select id="domain" aria-label="观察域"></select></nav>
<section><table id="matrix"></table><p id="hint"></p>
<div class="muted">金框标出刚学完时的分数。灰色表示尚未训练过的域，不参与遗忘计算。第一阶段各方法共用同一初始条件。</div></section>
<p id="context"></p><p class="muted">A CWRU　 B JNU　 C UESTC　 D Ottawa　 E PU　 F SEU<br>三种子仅用于探索。历史数据来自 2026-12-05 的六域运行，回放试验只覆盖所选两域或三域。</p></main>
<script>
const all=DATASET, $=id=>document.getElementById(id), avg=a=>a.reduce((s,x)=>s+x,0)/a.length,
 fmt=v=>v.toFixed(2), labels={seq:'顺序训练',extra:'加抽新域',random:'随机回放',balanced:'域×类均衡回放'};
function options(id,obj){$(id).innerHTML=Object.entries(obj).map(([k,v])=>'<option value="'+k+'">'+v+'</option>').join('')}
options('exp',Object.fromEntries(Object.keys(all).map(k=>[k,k])));
function draw(reset){
 const e=all[$('exp').value], t=e.tasks, n=t.length, scores=e.scores_percent;
 if(reset){options('method',Object.fromEntries(Object.keys(scores).map(k=>[k,labels[k]])));if(scores.random)$('method').value='random';
 options('domain',Object.fromEntries(t.map((s,i)=>[i,'追踪 '+s])))}
 let sum='<tr><th>方法</th><th>末端均值</th><th>旧域均值</th><th>最后一域</th><th>AF ↓</th></tr>';
 for(const [k,d] of Object.entries(scores)){
 const a=($('seed').value?[d[$('seed').value]]:Object.values(d)).map(r=>r[$('metric').value]);
 const m=t.map((_,i)=>t.map((_,j)=>avg(a.map(z=>z[i][j])))), last=m[n-1];
 const af=avg(a.map(z=>avg(t.slice(0,-1).map((_,j)=>Math.max(...z.slice(j,-1).map(r=>r[j]))-z[n-1][j]))));
 sum+='<tr><th>'+labels[k]+'</th>'+[avg(last),avg(last.slice(0,-1)),last[n-1],af].map(v=>'<td>'+fmt(v)+'</td>').join('')+'</tr>';
 if(k!==$('method').value)continue;
 $('matrix').innerHTML='<tr><th>训练结束</th>'+t.map(s=>'<th>'+s+'</th>').join('')+'</tr>'+m.map((r,i)=>'<tr><th>'+t[i]+'</th>'+r.map((v,j)=>'<td class="'+(i===j?'diag':'')+'" style="'+(i<j?'color:#788998':'background:hsl(173,45%,'+(97-v*.7)+'%);color:'+(v>62?'white':'#132d42'))+'">'+fmt(v)+'</td>').join('')+'</tr>').join('');
 const j=+$('domain').value, diff=last[j]-m[j][j];
 $('hint').textContent=t[j]+' 刚学完为 '+fmt(m[j][j])+(j===n-1?'，它是最后一域，暂无后续遗忘观测。':'，最终为 '+fmt(last[j])+'，变化 '+(diff>0?'+':'')+fmt(diff)+' 分。');
 }
 $('summary').innerHTML=sum;
 $('context').textContent=n===6?'历史运行只做了顺序训练。请切换到两域或三域实验查看回放。':n===3?'留意 B 列的对角线。回放可能改善最终均值，同时降低刚学完 B 时的表现。':'试着切换两种 BC 划分，看看同一种回放方法能否一直改善旧域表现。';
}
document.querySelectorAll('select').forEach(s=>s.onchange=()=>draw(s.id==='exp'));draw(true)
</script></html>"""
(here/'实验对照.html').write_text(html.replace('DATASET', json.dumps(data)),encoding='utf8')
