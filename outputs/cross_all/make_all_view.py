"""Build one offline, public-only reviewer, retaining article-level attribution.

Run score_all.py then make_all_view.py for the complete public set.
For a provisional snapshot run both commands with --progress.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / 'sft_cross_genre'
CHECKSUMS_LF = '43dc91e86f91bb76440b7c09481e71d38085f6723aacae855a9341c1565ae315'
PUBLIC = [('generalization', 200, 'generalization/index.csv', 'generalization/test.jsonl', OLD/'predictions.jsonl'),
          ('public', 515, 'supplemental/index_515.csv', 'supplemental/public_515.jsonl', HERE/'pred_public.jsonl')]


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def by_id(items):
    result = {}
    for x in items:
        check(x['id'] not in result, 'Repeated ID')
        result[x['id']] = x
    return result


def csv_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def decode(blob):
    return by_id(json.loads(line) for line in blob.splitlines() if line.strip())


def load(progress=False):
    data = HERE/'input'
    scored = HERE/('scores_progress' if progress else 'scores')
    checksums = (data/'SHA256SUMS').read_text(encoding='utf8')
    check(sha(checksums.encode()) == CHECKSUMS_LF, 'Unexpected public release')
    expected = {p: h for h, p in (s.split() for s in checksums.splitlines())}
    def checked(path):
        f = data/path
        check(sha(f.read_bytes()) == expected[path], f'Changed public input: {path}')
        return f
    # Pin the exact public allowlist before reading scored rows. Never load nonpublic
    # originals, predictions or raw labels, even when a combined score file exists.
    credits = by_id(csv_rows(checked('sources/attribution_715.csv')))
    check(len(credits)==715, 'Attribution list is incomplete')
    accepted = set(credits)
    scores = by_id(row for row in csv_rows(scored/'per_item.csv') if row['id'] in accepted)
    audit = json.loads((scored/'audit.json').read_bytes())
    check((audit['status']=='progress') == progress, 'Wrong scoring directory')
    result = []
    universe = set()
    counts = {}
    for part, n, index_name, gold_name, pred_file in PUBLIC:
        index = by_id(csv_rows(checked(index_name)))
        gold = decode(checked(gold_name).read_bytes())
        check(len(index)==n and index.keys()==gold.keys() and universe.isdisjoint(index)
              and index.keys() <= accepted, f'Invalid {part} ID set')
        universe.update(index)
        origin = audit['files'][part]
        size = origin.get('predictions',0)
        check(size==n or (progress and part=='public' and 0<=size<n), f'Missing {part} predictions')
        blob = pred_file.read_bytes() if size else b''
        # Prediction batches are appended atomically. A snapshot may be a strict prefix.
        if progress:
            blob = b''.join(blob.splitlines(keepends=True)[:size])
        check(not size or sha(blob)==origin['predictions_sha256'], f'Score again after prediction changes: {part}')
        pred = decode(blob)
        check(len(pred)==size and pred.keys()==(index.keys() & scores.keys()), f'Misaligned {part} scores')
        counts[part] = size
        for k, p in pred.items():
            r, s, a = gold[k], scores[k], credits[k]
            check(s['partition']==part and all(s[f]==v for f,v in index[k].items()) and
                  int(s['new_tokens'])==p['new_tokens'] and bool(int(s['hit_token_limit']))==p['hit_token_limit'],
                  f'{k}: inconsistent metadata')
            check(sha(r['text'].encode())==a['待标注正文SHA256'] and s['source_code']==a['来源代码']
                  and s['genre']==a['采样组'], f'{k}: attribution mismatch')
            check(len(r['chains'])==int(s['ref_chains']), f'{k}: inconsistent reference')
            if int(s['json_valid']):
                parsed = json.loads(p['raw_output'])
                check(len(parsed['chains'])==int(s['pred_chains']), f'{k}: bad predicted count')
            for name in ['overall','activity_name','edge_only','person']:
                tp, ref, output = [int(s[f'{name}_{field}']) for field in ('tp','gold','predicted')]
                check(0<=tp<=min(ref,output) and abs(float(s[name+'_f1'])-2*tp/max(1,ref+output))<1e-12,
                      f'{k}: bad F1 for {name}')
            result.append(dict(id=k, text=r['text'], ref={'chains':r['chains']}, raw=p['raw_output'],
                               s=s, credit=a, title=a['标题或原文件']))
    check(universe==accepted and len(result)==len(scores) and (progress or len(result)==715), 'Public coverage mismatch')
    result.sort(key=lambda x:x['id'])
    for part in counts:
        group = [r for r in result if r['s']['partition']==part]
        rows = csv_rows(scored/'groups.csv')
        for key in sorted({r['s']['genre'] for r in group}):
            r, = [x for x in rows if x['dimension']=='partition_genre' and x['group']==part+'|'+key]
            subset = [x for x in group if x['s']['genre']==key]
            check(len(subset)==int(r['n']) and all(sum(int(x['s']['overall_'+f]) for x in subset)==int(r['overall_'+f])
                  for f in ['tp','predicted','gold']), f'{part} {key}: totals mismatch')
    licences = {k:checked('sources/'+src+'_LICENSE.txt').read_text(encoding='utf-8-sig')
                for k,src in [('aud','That_Backpacker'),('sam','Nomadic_Samuel')]}
    public_totals = dict(Counter(x['采样组'] for x in credits.values()))
    return dict(rows=result, progress=progress, counts=counts, licences=licences, publicTotals=public_totals)


PAGE = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>跨来源活动链 · 公开样本复核</title>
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
.summary .scroll{overflow-x:auto}
.matrix{font-size:13px;white-space:nowrap}
.matrix td,.matrix th{padding:8px 11px;text-align:right}
.matrix td:first-child,.matrix th:first-child{text-align:left}
.matrix th{font-size:12px;color:var(--sub);background:#f5f8f9;font-weight:500}
.matrix tr:first-child td{color:var(--teal);background:#e9f5f3;font-weight:600}
.matrix .splitRow + .genreRow td{border-top:2px solid #bdcdd8}
.matrix .splitRow td{background:#f6f8fa}
.goto{background:transparent;border:0;padding:1px 0;color:var(--teal);font-weight:600}
.goto:hover{text-decoration:underline}
.matrix .fscore{min-width:108px;font-weight:600}
.rail{width:100%;height:3px;border-radius:4px;margin-top:3px;background:#e6eff0}
.bar{height:100%;background:var(--teal);border-radius:4px}
.scope{margin:0 14px 14px;border-left:3px solid var(--teal);padding:10px 13px;background:#eef7f6;color:#31575a;font-size:13px}
#caution{font-weight:600}
#panel.summary{grid-template-columns:minmax(0,1fr)}
#panel.summary section{scrollbar-gutter:auto}
#panel.summary section h3{padding:10px 12px}
@media(max-width:1050px){.matrix td,.matrix th{padding:7px 8px}.matrix .fscore{min-width:84px}.matrix{font-size:12px}}
@media(max-width:780px){#panel.summary section{max-height:none}.sample .line{font-size:11px}}
</style></head>
<body><div class="page">
<header class="line apart"><h1>跨来源活动链 · 公开样本复核</h1><span>Qwen3-4B &nbsp; / &nbsp; SFT 第 3 轮 &nbsp; / &nbsp; <span id="tag"></span></span></header>
<div class="body"><aside><div class="filters">
<input id="search" aria-label="查找 ID、标题或原文" type="search" placeholder="查找 ID、标题或原文">
<select id="partition" aria-label="分区"><option value="">全部公开分区</option></select>
<select id="genre" aria-label="文体"><option value="">全部文体</option></select>
<select id="source" aria-label="来源"><option value="">全部来源</option></select>
<select id="status" aria-label="空链及其他错误"><option value="">全部结果</option></select>
<select id="sort" aria-label="排序"><option value="id">按 ID 排序</option><option value="low">整体 F1 从低到高</option><option value="high">整体 F1 从高到低</option></select>
<div class="line apart"><span class="muted" id="count" aria-live="polite"></span><button id="reset" class="link">重置筛选</button></div>
</div><div id="list" aria-label="样本列表"></div></aside>
<main><div class="line apart"><div id="info"><h2 id="title"></h2><div class="line" id="meta"></div></div>
<div class="line"><button id="prev">上一篇</button><small id="pos"></small><button id="next">下一篇</button></div></div>
<div class="note"><span id="caution"></span>参考标签由模型预标注，仅部分经过语义复核。分数衡量预测与参考的一致性，复核时请以原文为依据。</div>
<nav><button data-tab="summary">文体汇总</button><button data-tab="compare">逐链对照</button><button data-tab="scores">评分明细</button>
<button data-tab="json">原始 JSON</button><button data-tab="source">来源与署名</button><span id="metrics"></span></nav>
<div id="panel"></div><footer>节点序号仅在各自人物链内有效。相邻边表示活动顺序，未必发生位移。按 ← 或 → 切换篇目。</footer></main></div>
</div>
<script type="application/json" id="payload">__DATA__</script>
<script>
"use strict";
const $=id=>document.getElementById(id), db=JSON.parse($('payload').textContent),rows=db.rows;
const el=(tag,text,cls)=>{const n=document.createElement(tag);if(text!=null)n.textContent=text;if(cls)n.className=cls;return n};
const src={wn:'Wikinews',raib:'英国铁路事故调查局',maib:'英国海事事故调查局',bike:'Credit Card Bike Touring',pf:'Paul F. Uhlir 游记',aaib:'英国航空事故调查局',ntsb:'美国国家运输安全委员会',voa:'VOA News',aud:'That Backpacker',sam:'Nomadic Samuel',kl:'吉隆坡游记'};
const parts={generalization:'原测试集',public:'公开补充集'};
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
let selected=location.hash.slice(1),tab=location.hash?'compare':'summary',visible=[],items=[];
for(const [k,name] of Object.entries(parts))$('partition').add(new Option(name+' · '+db.counts[k],k));
$('tag').textContent=(db.progress?'阶段预览 · ':'')+rows.length+' / 715 篇';
$('caution').textContent=db.progress?'阶段预览，仅含已评分篇目，暂不能代表完整分布。 ':'';
for(const name of new Set(rows.map(r=>r.s.genre))) $('genre').add(new Option(name,name));
for(const [k,name] of Object.entries(src)) if(rows.some(x=>x.s.source_code===k))$('source').add(new Option(k+' · '+name,k));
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

const sum=(rs,name)=>rs.reduce((a,x)=>a+Number(x.s[name]),0);
function micro(rs,k='overall'){
 const den=sum(rs,k+'_predicted')+sum(rs,k+'_gold');
 return den ? 2*sum(rs,k+'_tp')/den : null;
}
const measure=v=>v===null?'—':(100*v).toFixed(2)+'%';
function inspect(field,value){
 if(field)$(field).value=value;
 selected='';tab='compare';refresh();
}
function breakdown(){
 const boxEl=box('当前筛选的严格评分','summary',visible.length+' 篇 · 按事实数汇总');
 if(!visible.length){boxEl.append(el('p','没有符合条件的公开篇目，请改变筛选条件或重置。','tip'));return}
 const table=el('table',null,'matrix'),head=el('thead'),body=el('tbody');
 tr(head,['点击进入复核','篇数','整体 F1','名称 F1','相邻边 F1','漏抽 / 非空','误报 / 空链','无效'],'th');
 table.append(head,body);
 const entries=[['全部选中',visible,null,'']];
 for(const name of Object.keys(parts)){
   const rs=visible.filter(x=>x.s.partition===name);
   if(rs.length)entries.push([parts[name],rs,'partition',name]);
 }
 const groups=Object.keys(db.publicTotals).map(name=>[name,visible.filter(x=>x.s.genre===name),'genre',name])
   .filter(item=>item[1].length).sort((a,b)=>(micro(b[1])??-1)-(micro(a[1])??-1));
 const max=Math.max(.01,...groups.map(x=>micro(x[1])??0));
 for(const [name,rs,field,value] of [...entries,...groups]){
   const trEl=el('tr',null,field==='genre'?'genreRow':'splitRow');
   const cell=el('td'),btn=el('button',name,'goto');
   btn.onclick=()=>inspect(field,value);cell.append(btn);trEl.append(cell,el('td',String(rs.length)));
   const score=el('td',measure(micro(rs)),'fscore');
   if(field==='genre'&&micro(rs)!==null){
     const rail=el('div',null,'rail'),bar=el('div',null,'bar');
     bar.style.width=String(micro(rs)*100/max)+'%';rail.append(bar);score.append(rail);
   }
   const empties=sum(rs,'gold_empty'),nonempty=rs.length-empties;
   trEl.append(score,el('td',measure(micro(rs,'activity_name'))),el('td',measure(micro(rs,'edge_only'))),
     el('td',nonempty?sum(rs,'nonempty_missed')+' / '+nonempty:'—'),el('td',empties?sum(rs,'empty_false_positive')+' / '+empties:'—'),
     el('td',String(rs.length-sum(rs,'json_valid'))));
   body.append(trEl);
 }
 const scroll=el('div',null,'scroll');scroll.append(table);
 const scope='完整资料有 1,050 篇。公开部分共 715 篇，其中原测试集 200 篇、公开补充集 515 篇。现代个人生活日记 150 篇、社交媒体长帖 150 篇和另 35 篇个人游记属于受限材料，均未纳入本页。';
 const method='先合并各篇的命中数、预测数和参考数，再计算 micro-F1。漏抽仅计参考非空但输出有效空链的篇目，误报仅计参考为空但输出有效非空链的篇目。无效输出另列，评分时视为没有预测事实。无分母处显示“—”。';
 boxEl.append(scroll,el('p',method,'tip'),el('p',scope,'scope'));
}

function show(id,scroll){
  const i=visible.findIndex(r=>r.id===id),r=visible[i];
  selected=id; $('panel').replaceChildren();$('panel').className=tab;
  for(const button of tabButtons)button.setAttribute('aria-pressed',String(button.dataset.tab===tab));
  $('prev').disabled=i<=0;$('next').disabled=i<0||i+1===visible.length;
  $('pos').textContent=r?(i+1)+' / '+visible.length:'0 / 0';
  $('title').textContent=r?r.id+'  ·  '+r.title:'没有符合条件的篇目';
  $('meta').replaceChildren();$('metrics').textContent='';
  if(tab==='summary'){
    $('title').textContent='各类公开文本的抽取表现';$('meta').append(el('span','原测试集 '+db.counts.generalization+' / 200   ·   公开补充集 '+db.counts.public+' / 515   ·   左侧筛选将同步更新下表'));
    $('prev').disabled=true;$('next').disabled=true;$('pos').textContent='共 '+visible.length+' 篇';
    $('metrics').textContent='当前整体 F1  '+measure(micro(visible));
    items.forEach(b=>b.setAttribute('aria-current','false'));breakdown();return;
  }
  if(!r){box('请调整筛选条件或重置筛选');return}
  items.forEach((b,j)=>b.setAttribute('aria-current',String(j===i)));
  if(scroll)items[i].scrollIntoView({block:'nearest',inline:'nearest'});
  const s=r.s;
  $('meta').append(el('span',parts[s.partition]+'  /  '+s.genre+'  /  '+s.source_code+'  /  '+s.word_count+' 词  /  参考 '+s.ref_chains+' 条人物链'));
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
    if(db.licences[s.source_code])b.append(el('pre',db.licences[s.source_code]));
    if(['raib','maib','aaib'].includes(s.source_code))b.append(el('p','Contains public sector information licensed under the Open Government Licence v3.0.','tip'));
  }
}
function refresh(){
  const part=$('partition').value,q=$('search').value.trim().toLowerCase(),g=$('genre').value,c=$('source').value,k=$('status').value,order=$('sort').value;
  visible=rows.filter(r=>(!part||part===r.s.partition)&&(!g||r.s.genre===g)&&(!c||r.s.source_code===c)&&(!k||filters[k][1](r.s))
    &&(!q||[r.id,r.title,r.text].some(x=>x.toLowerCase().includes(q))));
  if(order!=='id')visible.sort((a,b)=>(order==='low'?1:-1)*(a.s.overall_f1-b.s.overall_f1));
  $('count').textContent='选中 '+visible.length+' / '+rows.length+' 篇';
  items=visible.map(r=>{
    const b=el('button',null,'sample'),a=el('div',null,'line apart'),z=el('div',null,'line apart muted');
    a.append(el('b',r.id),el('small','F1 '+f1(r.s,'overall')));
    z.append(el('span',(r.s.partition==='generalization'?'测试':'补充')+' · '+r.s.genre+' · '+r.s.source_code),el('span',status(r.s)));
    b.append(a,el('span',r.title,'title'),z);b.title=r.title;b.onclick=()=>{if(tab==='summary')tab='compare';show(r.id,false)};return b;
  });
  $('list').replaceChildren(...items);
  show(visible.some(r=>r.id===selected)?selected:visible[0]?.id,true);
}
function step(offset){const r=visible[visible.findIndex(r=>r.id===selected)+offset];if(r)show(r.id,true)}
$('prev').onclick=()=>step(-1);$('next').onclick=()=>step(1);
$('search').oninput=refresh;
for(const id of ['partition','genre','source','status','sort'])$(id).onchange=refresh;
$('reset').onclick=()=>{$('search').value='';for(const id of ['partition','genre','source','status','sort'])$(id).selectedIndex=0;selected='';refresh()};
for(const button of tabButtons)button.onclick=()=>{tab=button.dataset.tab;show(selected,false)};
document.addEventListener('keydown',e=>{
  if(tab==='summary'||['INPUT','SELECT','TEXTAREA'].includes(e.target.tagName)||e.altKey||e.ctrlKey||e.metaKey||e.shiftKey)return;
  if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();step(e.key==='ArrowLeft'?-1:1)}
});
refresh();
</script></body></html>"""



def build(progress=False):
    payload = json.dumps(load(progress),ensure_ascii=False,separators=(',',':'),allow_nan=False)
    safe = payload.replace('&', '\\u0026').replace('<','\\u003c').replace('>','\\u003e')
    output = HERE/('review_progress.html' if progress else 'review.html')
    html = PAGE.replace('__DATA__', safe)
    tmp = output.with_suffix('.html.tmp')
    tmp.write_text(html,encoding='utf8')
    tmp.replace(output)
    print('Saved',output,output.stat().st_size,'bytes.')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--progress',action='store_true',help='Preview only the scored subset from scores_progress')
    build(p.parse_args().progress)

