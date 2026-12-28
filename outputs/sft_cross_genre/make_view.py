"""Create a single-file, offline Chinese reviewer after score.py has finished."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent


def keyed(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.DictReader(f) if path.suffix == ".csv" else (json.loads(s) for s in f if s.strip())
        result = {}
        for r in rows:
            if r["id"] in result:
                raise ValueError(f"Duplicate {r['id']} in {path}")
            result[r["id"]] = r
        return result


def load(root):
    dataset = root / "input/generalization"
    index = keyed(dataset / "index.csv")
    gold = keyed(dataset / "test.jsonl")
    pred = keyed(root / "predictions.jsonl")
    scores = keyed(root / "scores/per_item.csv")
    credit = keyed(root / "input/sources/attribution_715.csv")
    if not (len(index) == 200 and index.keys() == gold.keys() == pred.keys() == scores.keys() <= credit.keys()):
        raise ValueError("Expected 200 aligned IDs with attributions")
    audit = json.loads((root / "scores/audit.json").read_bytes())
    if hashlib.sha256((root / "predictions.jsonl").read_bytes()).hexdigest() != audit["predictions_sha256"]:
        raise ValueError("Predictions changed since scoring")
    result = []
    for k, meta in index.items():
        r, p, s, a = gold[k], pred[k], scores[k], credit[k]
        if any(s[n] != v for n, v in meta.items()) or int(s["new_tokens"]) != p["new_tokens"]:
            raise ValueError(f"{k} index or prediction mismatch")
        if (hashlib.sha256(r["text"].encode()).hexdigest() != a["待标注正文SHA256"] or
                s["source_code"] != a["来源代码"]):
            raise ValueError(f"{k} attribution mismatch")
        if int(s["json_valid"]):
            parsed = json.loads(p["raw_output"])
            if len(parsed["chains"]) != int(s["pred_chains"]):
                raise ValueError(f"{k} invalid chain count")
        result.append(dict(id=k, text=r["text"], ref={"chains": r["chains"]}, raw=p["raw_output"],
                           s=s, credit=a, title=a["标题或原文件"]))
    return result


PAGE = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>跨来源活动链 · 逐篇复核</title>
<style>
*{box-sizing:border-box}
:root{--ink:#182f42;--text:#324d61;--sub:#576f80;--rule:#d7e1e6;--teal:#006d66;--blue:#265b99;--red:#a1441b;--soft:#f2f6f7}
body{margin:0;background:var(--soft);font:14px/1.55 "Segoe UI","Microsoft YaHei",sans-serif;color:var(--ink);font-variant-numeric:tabular-nums}
h1,h2,h3,p{margin:0}button,select,input{font:inherit;color:inherit;background:white;border:1px solid var(--rule);padding:6px 10px;border-radius:6px;cursor:pointer}
button:hover,select:hover{border-color:var(--teal);background:#f0f8f6}
button:disabled{opacity:.45;cursor:auto}
:focus-visible{outline:3px solid #68aeb9;outline-offset:1px}
.line{display:flex;align-items:center;gap:10px;flex-wrap:wrap}.apart{justify-content:space-between}
header{padding:12px 22px;background:var(--ink);color:white}
header h1{font-size:19px;font-weight:600;letter-spacing:.4px}
header span{color:#cae6e9;font-size:13px}
.page{display:flex;flex-direction:column;height:100vh;height:100dvh}
.body{display:grid;grid-template-columns:255px minmax(0,1fr);min-height:0;flex:1}
aside{display:flex;flex-direction:column;min-height:0;background:white;border-right:1px solid var(--rule)}
.filters{padding:14px 14px 9px;display:grid;gap:7px;border-bottom:1px solid var(--rule)}
.filters input{cursor:text}.filters input,.filters select{min-width:0;width:100%;font-size:13px}
.muted,small{color:var(--sub);font-size:12px}
.link{border:none;font-size:13px;padding:3px 5px;color:var(--teal)}
#list{overflow:auto;flex:1}
.sample{display:block;text-align:left;width:100%;padding:10px 14px;border:0;border-radius:0;border-left:4px solid transparent;border-bottom:1px solid #e7edef}
.sample[aria-current=true]{background:#e5f3f0;border-left-color:var(--teal)}
.sample .title{white-space:nowrap;overflow:hidden;text-overflow:ellipsis;display:block;font-size:13px;margin:4px 0}
.sample .line{gap:4px}
main{padding:18px 20px 12px;display:flex;flex-direction:column;min-height:0;min-width:0}
#info{flex:1;min-width:0}
#title{font-size:19px;line-height:1.35;overflow-wrap:anywhere}
#meta{font-size:13px;color:var(--text);margin-top:5px}
.flag{background:#fbeee1;border-radius:4px;padding:2px 7px;color:var(--red);font-size:12px}
.note{font-size:12px;color:#6d5322;background:#fcf6e6;padding:7px 11px;border-radius:5px;margin:12px 0}
nav{display:flex;align-items:center;flex-wrap:wrap;gap:4px}
nav button{font-size:13px;color:var(--text);background:transparent;border:0;padding:6px 11px}
nav button[aria-pressed=true]{background:var(--ink);color:white}
#metrics{margin-left:auto;color:var(--text);font-size:13px}
#panel{flex:1;min-height:0;display:grid;gap:10px;margin-top:10px}
#panel.compare{grid-template-columns:1.13fr 1fr 1fr}
#panel.json{grid-template-columns:1fr 1fr}
section{min-width:0;min-height:0;background:white;border-radius:8px;border:1px solid var(--rule);overflow:auto;scrollbar-gutter:stable}
section h3{font-size:14px;position:sticky;top:0;background:white;padding:11px 14px;border-bottom:1px solid var(--rule);z-index:1}
.ref h3,.ref b{color:var(--teal)}.pred h3,.pred b{color:var(--blue)}
.passage{font:17px/1.65 Georgia,"Times New Roman",serif;color:#283a4b;white-space:pre-wrap;padding:14px 17px;overflow-wrap:anywhere}
.chain{padding:13px 14px;overflow-wrap:anywhere;border-bottom:1px solid var(--rule)}
.person{font-weight:650;font-size:15px}.occupation{color:var(--sub);font-size:13px}
.node{margin-top:9px;display:grid;grid-template-columns:24px 1fr;gap:6px}
.node b{display:inline-grid;place-items:center;align-self:start;background:#eef4f7;border-radius:4px;font-size:12px;padding:2px 0}
.attrs{font-size:12px;color:var(--sub);margin-top:2px}
.edges{font-size:13px;margin-top:12px;background:var(--soft);padding:8px 10px;color:var(--text);border-radius:6px}
.edges div+div{margin-top:5px}.edges b{margin-right:10px}
pre{margin:0;font:13px/1.6 Consolas,monospace;white-space:pre-wrap;overflow-wrap:anywhere;padding:15px}
table{border-collapse:collapse;width:100%;font-size:14px}
th,td{padding:9px 14px;text-align:right;border-bottom:1px solid var(--rule)}
th{background:var(--soft)}td:first-child,th:first-child{text-align:left;white-space:nowrap}
tr:first-child td{font-weight:600;color:var(--teal)}
.credit td{text-align:left;overflow-wrap:anywhere}.credit td:first-child{width:180px}
.tip{padding:14px;color:var(--sub);font-size:13px}.tip.warn{color:var(--red)}
footer{font-size:12px;color:var(--sub);padding-top:9px}
@media(max-width:1150px){.body{grid-template-columns:220px minmax(0,1fr)}main{padding:12px}
#panel.compare{grid-template-columns:1fr 1fr;grid-template-rows:32% minmax(0,1fr)}#panel.compare section:first-child{grid-column:1/-1}#metrics{margin:4px 0 0}}
@media(max-width:780px){.page{height:auto}.body{display:block}.filters{grid-template-columns:1fr 1fr}.filters .line{grid-column:1/-1}
#list{display:flex;flex:0 0 auto;overflow-x:auto}.sample{width:210px;flex-shrink:0}.sample[aria-current=true]{border-left-color:var(--teal)}
#panel.compare,#panel.json{display:flex;flex-direction:column}section{max-height:65vh}#info{flex:1 0 100%}
header{padding:10px 14px}table{font-size:13px}th,td{padding:8px}.credit td:first-child{width:95px}}
</style></head>
<body><div class="page">
<header class="line apart"><h1>跨来源活动链 · 逐篇复核</h1><span>Qwen3-4B &nbsp; / &nbsp; SFT 第 3 轮 &nbsp; / &nbsp; 200 篇</span></header>
<div class="body"><aside><div class="filters">
<input id="search" aria-label="查找 ID、标题或原文" type="search" placeholder="查找 ID、标题或原文">
<select id="genre" aria-label="文体"><option value="">全部文体</option></select>
<select id="source" aria-label="来源"><option value="">全部来源</option></select>
<select id="status" aria-label="空链及其他错误"><option value="">全部结果</option></select>
<select id="sort" aria-label="排序"><option value="id">按 ID 排序</option><option value="low">整体 F1 从低到高</option><option value="high">整体 F1 从高到低</option></select>
<div class="line apart"><span class="muted" id="count" aria-live="polite"></span><button id="reset" class="link">重置筛选</button></div>
</div><div id="list" aria-label="样本列表"></div></aside>
<main><div class="line apart"><div id="info"><h2 id="title"></h2><div class="line" id="meta"></div></div>
<div class="line"><button id="prev">上一篇</button><small id="pos"></small><button id="next">下一篇</button></div></div>
<div class="note">参考标签由模型预标注，仅部分经过语义复核。分数衡量预测与参考的一致性，复核时请以原文为依据。</div>
<nav><button data-tab="compare">逐链对照</button><button data-tab="scores">评分明细</button>
<button data-tab="json">原始 JSON</button><button data-tab="source">来源与署名</button><span id="metrics"></span></nav>
<div id="panel"></div><footer>节点序号仅在各自人物链内有效。相邻边表示活动顺序，未必发生位移。按 ← 或 → 切换篇目。</footer></main></div>
</div>
<script type="application/json" id="payload">__DATA__</script>
<script>
"use strict";
const $=id=>document.getElementById(id), rows=JSON.parse($('payload').textContent);
const el=(tag,text,cls)=>{const n=document.createElement(tag);if(text!=null)n.textContent=text;if(cls)n.className=cls;return n};
const src={wn:'Wikinews',raib:'英国铁路事故调查局',maib:'英国海事事故调查局',bike:'Credit Card Bike Touring',pf:'Paul F. Uhlir 游记'};
const labels={overall:'整体',person:'人物',activity:'活动',activity_name:'活动名',edge_only:'相邻边',travel_info:'出行属性',travel_mode:'出行方式',travel_duration:'出行时长',time:'时间',content:'内容',chain_order:'链内顺序',activity_name_unscoped:'活动名（不分人物）',edge_unscoped:'边（不分人物）'};
const filters={
  gold_empty:['参考为空链',s=>+s.gold_empty],
  empty_false_positive:['空链误报',s=>+s.empty_false_positive],
  empty_correct:['空链正确',s=>+s.empty_correct],
  nonempty_missed:['非空漏抽（预测为空）',s=>+s.nonempty_missed],
  invalid:['格式无效',s=>!+s.json_valid],
  graph_issue:['图结构异常',s=>+s.graph_issue],
  hit_token_limit:['达到生成上限',s=>+s.hit_token_limit],
  long:['参考含长链（至少 5 个节点）',s=>s.long_chain==='5plus']
};
const fmt=x=>(100*Number(x)).toFixed(1)+'%';
const f1=(s,k)=>+s[k+'_gold'] + +s[k+'_predicted'] ? fmt(s[k+'_f1']) : '—';
const status=s=>!+s.json_valid?'格式无效':+s.empty_false_positive?'空链误报':+s.nonempty_missed?'非空漏抽':+s.graph_issue?'结构异常':+s.hit_token_limit?'达到生成上限':+s.empty_correct?'空链正确':'';
const tabButtons=[...document.querySelectorAll('[data-tab]')];
let selected=location.hash.slice(1),tab='compare',visible=[],items=[];
for(const name of new Set(rows.map(r=>r.s.genre))) $('genre').add(new Option(name,name));
for(const [k,name] of Object.entries(src)) $('source').add(new Option(k+' · '+name,k));
for(const [k,[label,fn]] of Object.entries(filters)) $('status').add(new Option(label+' · '+rows.filter(r=>fn(r.s)).length,k));
function box(title,cls,summary){
  const b=el('section',null,cls), h=el('h3',null,'line apart');
  h.append(el('span',title));if(summary)h.append(el('small',summary));b.append(h);$('panel').append(b);return b;
}
function drawChains(title,cls,chains,s){
  const side=cls==='pred'?'pred':'ref';
  const count=chains?s[side+'_nodes']+' 节点 · '+s[side+'_edges']+' 边':'格式无效';
  const b=box(title,cls,count);
  if(!chains){b.append(el('p',s.error==='schema'?'结构未通过校验，请查看原始 JSON。':'无法解析为严格 JSON，请查看原始输出。','tip warn'));return}
  if(!chains.length){b.append(el('p','空链 · 无人物活动','tip'));return}
  for(const c of chains){
    const person=el('div',null,'chain');
    person.append(el('div',c.person.person_name,'person'));
    if(c.person.identity_occupation)person.append(el('div',c.person.identity_occupation,'occupation'));
    for(const n of c.nodes){
      const node=el('div',null,'node'),content=el('div',n.activity_name);
      const fields=[['地点',n.activity_place],['开始',n.activity_start_time],['持续',n.activity_duration]];
      for(const [key,value] of fields)if(value)content.append(el('div',key+'  '+value,'attrs'));
      node.append(el('b',n.sequence),content);person.append(node);
    }
    if(c.edges.length){
      const edges=el('div',null,'edges');
      for(const e of c.edges){
        const z=el('div');
        z.append(el('b',(e.from_sequence??'?')+' → '+(e.to_sequence??'?')));
        z.append(el('span',[e.travel_mode,e.travel_duration].filter(Boolean).join(' · ')||'未标出行属性'));
        edges.append(z);
      }
      person.append(edges);
    }
    b.append(person);
  }
}
function tr(table,values,tag='td'){
  const row=el('tr');for(const v of values)row.append(el(tag,v));table.append(row);
}
function details(s){
  const b=box('逐篇严格评分','',+s.exact_match?'整条完全一致':'整条未完全一致');
  const t=el('table');tr(t,['指标','命中','预测','参考','精确率','召回率','F1'],'th');
  for(const [k,label] of Object.entries(labels)){
    const p=+s[k+'_predicted'],g=+s[k+'_gold'];
    tr(t,[label,s[k+'_tp'],p,g,p?fmt(s[k+'_precision']):'—',g?fmt(s[k+'_recall']):'—',f1(s,k)]);
  }
  b.append(t,el('p','整体计入人物、活动名、地点、时间、相邻边与出行属性。其余各项存在重叠，不宜直接相加。分母为零处显示“—”。格式无效时按空预测计分。','tip'));
  const keys={new_tokens:'生成 token',aliases:'人物别名',adjacency_errors:'相邻结构异常',duplicate_ids:'重复序号',invalid_edge_references:'无效边引用',reversed_identical_names:'同名反向边',noncanonical_chains:'非标准序号链'};
  b.append(el('p',Object.entries(keys).map(([k,n])=>n+' '+s[k]).join('   ·   '),'tip'));
}
function show(id,scroll){
  const i=visible.findIndex(r=>r.id===id),r=visible[i];
  selected=id; $('panel').replaceChildren();$('panel').className=tab;
  for(const button of tabButtons)button.setAttribute('aria-pressed',String(button.dataset.tab===tab));
  $('prev').disabled=i<=0;$('next').disabled=i<0||i+1===visible.length;
  $('pos').textContent=r?(i+1)+' / '+visible.length:'0 / 0';
  $('title').textContent=r?r.id+'  ·  '+r.title:'没有符合条件的篇目';
  $('meta').replaceChildren();$('metrics').textContent='';
  if(!r){box('请调整筛选条件或重置筛选');return}
  items.forEach((b,j)=>b.setAttribute('aria-current',String(j===i)));
  if(scroll)items[i].scrollIntoView({block:'nearest',inline:'nearest'});
  const s=r.s;
  $('meta').append(el('span',s.genre+'  /  '+s.source_code+'  /  '+s.word_count+' 词  /  参考 '+s.ref_chains+' 条人物链'));
  if(status(s))$('meta').append(el('span',status(s),'flag'));
  $('metrics').textContent='F1   整体 '+f1(s,'overall')+'   ·   活动名 '+f1(s,'activity_name')+'   ·   边 '+f1(s,'edge_only');
  if(tab==='compare'){
    box('原文','',s.word_count+' 词').append(el('div',r.text,'passage'));
    drawChains('参考 · 模型预标注','ref',r.ref.chains,s);
    drawChains('SFT 预测','pred',+s.json_valid?JSON.parse(r.raw).chains:null,s);
  }else if(tab==='json'){
    box('参考 · 模型预标注','ref').append(el('pre',JSON.stringify(r.ref,null,2)));
    const b=box('SFT 原始输出','pred',s.new_tokens+' token');
    b.append(el('pre',r.raw));
    if(+s.json_valid){
      const d=el('details'),head=el('summary','展开缩进版','tip');d.append(head,el('pre',JSON.stringify(JSON.parse(r.raw),null,2)));b.append(d);
    }
  }else if(tab==='scores')details(s);
  else{
    const b=box('逐条来源与署名'),t=el('table',null,'credit');
    for(const [k,v] of Object.entries(r.credit))if(v)tr(t,[k,v]);
    b.append(t,el('p','本合集供非商业研究使用。各篇按原资料取段，部分移除了网页模板、重复导语或空白，另加活动链预标注。保留原文署名及相应许可。来源机构未为本项目背书。','tip'));
    if(['raib','maib'].includes(s.source_code))b.append(el('p','Contains public sector information licensed under the Open Government Licence v3.0.','tip'));
  }
}
function refresh(){
  const q=$('search').value.trim().toLowerCase(),g=$('genre').value,c=$('source').value,k=$('status').value,order=$('sort').value;
  visible=rows.filter(r=>(!g||r.s.genre===g)&&(!c||r.s.source_code===c)&&(!k||filters[k][1](r.s))
    &&(!q||[r.id,r.title,r.text].some(x=>x.toLowerCase().includes(q))));
  if(order!=='id')visible.sort((a,b)=>(order==='low'?1:-1)*(a.s.overall_f1-b.s.overall_f1));
  $('count').textContent='选中 '+visible.length+' / '+rows.length+' 篇';
  items=visible.map(r=>{
    const b=el('button',null,'sample'),a=el('div',null,'line apart'),z=el('div',null,'line apart muted');
    a.append(el('b',r.id),el('small','F1 '+f1(r.s,'overall')));
    z.append(el('span',r.s.genre+' · '+r.s.source_code),el('span',status(r.s)));
    b.append(a,el('span',r.title,'title'),z);b.title=r.title;b.onclick=()=>show(r.id,false);return b;
  });
  $('list').replaceChildren(...items);
  show(visible.some(r=>r.id===selected)?selected:visible[0]?.id,true);
}
function step(offset){const r=visible[visible.findIndex(r=>r.id===selected)+offset];if(r)show(r.id,true)}
$('prev').onclick=()=>step(-1);$('next').onclick=()=>step(1);
$('search').oninput=refresh;
for(const id of ['genre','source','status','sort'])$(id).onchange=refresh;
$('reset').onclick=()=>{$('search').value='';for(const id of ['genre','source','status','sort'])$(id).selectedIndex=0;selected='';refresh()};
for(const button of tabButtons)button.onclick=()=>{tab=button.dataset.tab;show(selected,false)};
document.addEventListener('keydown',e=>{
  if(['INPUT','SELECT','TEXTAREA'].includes(e.target.tagName)||e.altKey||e.ctrlKey||e.metaKey||e.shiftKey)return;
  if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();step(e.key==='ArrowLeft'?-1:1)}
});
refresh();
</script></body></html>"""


def build(root):
    payload = json.dumps(load(root), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    safe = payload.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
    output = root / "review.html"
    output.write_text(PAGE.replace("__DATA__", safe), encoding="utf8")
    print("Saved", output, output.stat().st_size, "bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE)
    build(parser.parse_args().root.resolve())
