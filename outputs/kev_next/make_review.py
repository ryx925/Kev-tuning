"""Create review.html from the Kev audit export. Purely a viewer. No model calls or rescoring."""
import argparse
import csv
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCES = {
    'external': HERE.parent / 'sft_cross_genre/input/generalization/test.jsonl',
    'public': HERE.parent / 'cross_all/input/supplemental/public_515.jsonl',
    'test': HERE.parents[1] / 'RL-test/datasets/activity_chains_refined_20261217/test.jsonl',
}
PLAN=json.loads((HERE/'locked.json').read_bytes())
DESC={'nli':'单向 NLI','old':'早期 Kev · 674 条','loss':'新损失 · 674 条','E0':'E0 上轮 Kev','E1':'E1 旧损失 · 1492 条','C':'C 短程对照','E2':'E2 动态难例','E3_5':'E3 高分负例 5%','E3_10':'E3 前 10%','E3_20':'E3 高分负例 20%','E4':'E4 对比损失','E6':'E6 双次 Dropout','E7':'E7 组合'}
DESC.update({f'E5_{r}':f'E5 SFT 候选 {r}%'for r in [30,50,70,100]})
METHODS={}
for tag,word in [('main',''),('mid',' · 中间'),('tight',' · 严格')]:
 for k in PLAN[tag]['records']:
  METHODS[k if tag=='main' else k+'_'+tag]=DESC.get(k,'重复 · '+k[7:])+word
MAIN=PLAN['main']['choice']
STRICT=PLAN['tight']['choice']+'_tight'
METHODS[MAIN]+=' · 入选'
METHODS[MAIN+'_mid']+=' · 复核'
METHODS[STRICT]+=' · 入选'
METHODS.update({'E8':'E8 负例惩罚 · 补充','E8_repeat':'E8 换种子 · 补充','E0_cal':'E0 扩展校准','E3_10_cal':'E3 扩展校准'})
FIELDS = 'key no split id actor g p book source group vote a b reason_a reason_b'.split()


def prepare(details):
    with details.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        columns = set(reader.fieldnames or [])
        missing = set(FIELDS) - columns
        if missing:
            raise ValueError(f'Missing audit columns: {missing}')
        names = {m: name for m, name in METHODS.items()
                 if {m+'_score', m+'_threshold', m+'_accept'} <= columns}
        if not {MAIN, 'nli'} <= set(names):
            raise ValueError('Both selected Kev and nli are required.')
        rows = []
        seen = set()
        for raw in reader:
            r = {k: raw[k] or '' for k in FIELDS}
            token = (r['split'], r['key'])
            if token in seen or r['split'] not in SOURCES:
                raise ValueError(f'Invalid row key: {token}')
            seen.add(token)
            for k in ('a', 'b', 'vote'):
                r[k] = r[k].strip().upper()
                if r[k] not in {'Y', 'N', 'X', 'U', 'D'}:
                    raise ValueError(f'Unknown AI vote at {token}, field {k}')
            for m in names:
                # Use the decisions exported by the evaluator directly. Each score uses a single checkpoint.
                for suffix in ('_score', '_threshold'):
                    r[m+suffix] = raw[m+suffix] or ''
                acceptance = raw[m+'_accept'].strip().lower()
                if acceptance not in {'0', '1', '0.0', '1.0', 'true', 'false'}:
                    raise ValueError(f'Unknown {m} decision at {token}')
                r[m+'_accept'] = '1' if acceptance in {'1', '1.0', 'true'} else '0'
            rows.append(r)
    if not rows:
        raise ValueError('Empty details.csv')
    rows.sort(key=lambda r: (r['split'] != 'external', re.sub(r'\d+$', '', r['no']),
                             int((re.search(r'\d+$', r['no']) or ['0'])[0])))
    texts = {}
    for split, path in SOURCES.items():
        ids = {r['id'] for r in rows if r['split'] == split}
        texts[split] = {}
        with path.open(encoding='utf-8-sig') as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    if item['id'] in ids:
                        texts[split][item['id']] = item['text']
        missing = ids - set(texts[split])
        if missing:
            raise ValueError(f'Missing {split} source IDs: {missing}')
    # Prevent HTML-like snippets in source text from breaking out of the JSON script.
    return json.dumps(dict(rows=rows, names=names, texts=texts), ensure_ascii=False,
                      separators=(',', ':')).replace('<', r'\u003c').replace('>', r'\u003e').replace('&', r'\u0026')


PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>Kev 微调实验复核 · Kev 单模型试验</title>
<style>
:root{color-scheme:light;--fg:#172d38;--sub:#506872;--line:#d9e2e5;--teal:#086c64;--mint:#e7f5f1;--sand:#fbf3e6;--paper:white;--bg:#f1f5f6}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.55 "Segoe UI","Microsoft YaHei",system-ui,sans-serif}
header{background:#103337;color:#fff}
.wrap{width:min(1510px,96%);margin:auto}
header .wrap,.flex,.pager,.toolbar,.flags{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
header .wrap{padding:16px 0;justify-content:space-between}
header small{font:600 11px/1.4 Consolas,monospace;letter-spacing:2px;color:#8fdcd0}
h1,h2,h3,p{margin:0}
h1{font-size:24px;font-weight:650;letter-spacing:.5px}
h2{font-size:19px}h3{font-size:15px}
header p{font-size:13px;color:#d5eae9}
.filters{margin:16px 0 10px;display:grid;grid-template-columns:1.4fr 1fr 1.15fr 1.1fr 1.35fr 1.35fr 1.6fr auto;gap:9px;align-items:end}
label{font-size:12px;color:var(--sub);font-weight:600}
select,input,button{font:inherit;background:white;border:1px solid #cedbdd;border-radius:7px;color:var(--fg);height:36px;padding:0 10px}
select,input{margin-top:4px;font-size:14px;font-weight:400;width:100%;min-width:0}
label{min-width:0}button,select{cursor:pointer}button:hover:not(:disabled){background:#eef8f6;border-color:var(--teal)}
button:disabled{opacity:.4;cursor:default}button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid #d79534;outline-offset:1px}
.toolbar,.pager{justify-content:space-between}
.toolbar{margin:12px 0;color:var(--sub);font-size:13px}
#count{font-size:15px;color:var(--fg)}.flags{gap:7px}
.flags button{font-size:13px;height:30px;border-radius:18px}
.flags .on,.flags .on:hover:not(:disabled){color:white;background:var(--teal)}
.panes{display:grid;grid-template-columns:clamp(275px,25%,355px) minmax(0,1fr);align-items:start;gap:14px;padding-bottom:18px}
aside,article,#empty{border:1px solid var(--line);border-radius:12px;background:var(--paper);overflow:hidden}
aside{position:sticky;top:8px}
.listHead{padding:11px 14px;border-bottom:1px solid var(--line);font-size:13px;color:var(--sub);background:#fafcfc}
.listHead strong{color:var(--fg)}
#list{overflow-y:auto;max-height:clamp(480px,calc(100vh - 308px),1000px);scrollbar-gutter:stable}
.row{width:100%;height:auto;display:block;text-align:left;border:0;border-bottom:1px solid #e3eaea;border-radius:0;padding:11px 14px;font-size:14px;background:#fff}
.row.active{background:var(--mint);box-shadow:inset 4px 0 var(--teal)}
.row .flex{gap:7px;flex-wrap:nowrap;font-size:12px}
.row b{font:600 13px Consolas,monospace;color:var(--teal)}
.row .text{display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden;line-height:1.45;margin-top:5px;overflow-wrap:anywhere}
.pill{font-size:12px;font-weight:600;border-radius:5px;padding:3px 8px;white-space:nowrap;display:inline-block;color:#465969;background:#eaf0f3}
.ok{background:#e0f3ec;color:#09624f}.bad{background:#ffede7;color:#a33b23}.warn{background:#fbefce;color:#86530c}
.muted,.small{color:var(--sub)}.small{font-size:12px}.push{margin-left:auto}
article{padding:18px 22px;overflow-wrap:anywhere}
.pager{margin-bottom:6px}
.pager button{height:30px;font-size:13px}
.ids{font:12px/1.55 Consolas,monospace;color:var(--sub)}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin:15px 0 11px}
.pair section{border-radius:8px;border:1px solid var(--line);padding:12px 15px;background:#fafcfc}
.pair section:last-child{border-color:#bfdfd8;background:#f1faf7}
.pair p{font-size:17px;line-height:1.5;margin-top:5px}
.kicker{font-size:12px;font-weight:600;letter-spacing:.3px;color:var(--teal)}
.votes{padding:4px 0 9px;display:flex;align-items:center;flex-wrap:wrap;gap:10px;font-size:13px}
.note{background:var(--sand);border-radius:7px;padding:9px 13px;color:#624d30}
.title{display:flex;align-items:center;justify-content:space-between;gap:7px;flex-wrap:wrap;margin:18px 0 8px}
.table{overflow:auto}
table{border-collapse:collapse;width:100%;white-space:nowrap;font-size:13px}
th,td{text-align:left;padding:7px 9px;border-bottom:1px solid #e3eaec}
th{background:#f5f8f9;color:var(--sub);font-size:12px}
.num{font:13px/1.5 Consolas,monospace;text-align:right;font-variant-numeric:tabular-nums}
th:nth-child(2),th:nth-child(3){text-align:right}
tr.primary{background:#ecf8f4}tr.comparison{background:#f1f5fc}
.primary td:first-child{box-shadow:inset 3px 0 var(--teal)}.comparison td:first-child{box-shadow:inset 3px 0 #5579af}
.passage{font:17px/1.62 Georgia,"Times New Roman",serif;color:#233843;white-space:pre-wrap;padding:13px 16px;background:#f8fafb;border:1px solid var(--line);border-radius:8px}
details{margin-top:10px}summary{color:var(--teal);cursor:pointer;font-weight:600;padding:5px 0}details .passage{max-height:58vh;overflow:auto}
mark{background:#f9e7ad;color:inherit}.hint{margin-top:7px}
#empty{padding:50px;text-align:center}footer{color:var(--sub);font-size:12px;padding:0 0 24px}
@media(max-width:1140px){.filters{grid-template-columns:repeat(4,minmax(0,1fr))}article{padding:14px 15px}.panes{grid-template-columns:265px minmax(0,1fr)}}
@media(max-width:850px){.panes{grid-template-columns:minmax(0,1fr)}aside{position:static}#list{max-height:180px}.pair{gap:8px}.toolbar{align-items:flex-start}}
@media(max-width:610px){.filters{grid-template-columns:repeat(2,minmax(0,1fr))}.pair{grid-template-columns:1fr}.flags{gap:4px}.flags button{padding:0 8px}article{padding:12px}.pair p{font-size:16px}}
.judgment{display:grid;grid-template-columns:125px 1fr;gap:12px}.judgment+.judgment{border-top:1px solid #ebdfca;margin-top:6px;padding-top:6px}
.outcome{display:flex;align-items:center;gap:14px;flex-wrap:wrap;margin:12px 0 0}
.outcome .flex{border-left:3px solid #086c64;padding-left:9px}
.outcome .flex+.flex{border-color:#5579af}
.outcome button,.title button{height:29px;font-size:12px}
th,td{padding:5px 8px}.passage{margin-top:8px}
@media(max-width:600px){.judgment{grid-template-columns:1fr;gap:4px}.outcome{gap:6px}}
</style>
</head>
<body>
<header><div class="wrap"><div><small>KEV &nbsp; / &nbsp; 04 &nbsp; · &nbsp; 单模型</small><h1>Kev 微调实验复核</h1></div>
<p>两次 AI 盲审一致的接受、拒绝票用于二分类评估。AI 票并非人工金标。<br>默认显示两组泛化数据。每个 Kev 方案独立判断，NLI 仅作对照。</p></div></header>
<main class="wrap">
<div class="filters">
<label>编号或检索词<input id="q" type="search" autocomplete="off" placeholder="编号、人物、活动名"></label>
<label>数据分区<select id="split"><option value="">全部分区</option><option value="test">历史测试</option><option value="external">跨来源留出 200</option><option value="public">公开补充 515</option><option value="cross">两组泛化合计</option></select></label>
<label>原文来源<select id="source"><option value="">全部来源</option></select></label>
<label>AI 合议结果<select id="vote"><option value="">全部票别</option><option value="YN">仅 Y 与 N</option></select></label>
<label>主方法<select id="m"></select></label>
<label>对照方法<select id="c"></select></label>
<label>筛选条件<select id="mode"></select></label>
<button id="reset">重置</button>
</div>
<div class="toolbar"><div id="count" aria-live="polite"></div><div class="flags" id="flags"></div></div>
<div class="panes">
<aside><div class="listHead"><strong>候选名</strong><span style="float:right">↑ ↓ 切换样本</span></div><div id="list"></div></aside>
<article id="detail"></article>
<div id="empty" hidden>没有符合条件的记录。请调整筛选条件或重置。</div>
</div>
<footer>本页可离线使用。分数、阈值和判定均按实验导出结果展示。分歧、错配与待定样本不参与二分类指标。历史测试来自 activity_chains_refined_20261217，跨来源留出和公开补充来自 2026-12-26 版 RL-test。</footer>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
'use strict';
const $=id=>document.getElementById(id);
const {rows,names,texts}=JSON.parse($('data').textContent);
const votes={Y:'接受',N:'拒绝',X:'事件错配',D:'分歧',U:'待定'};
const modes={all:'所有判定',fp:'误收',fn:'误拒',x:'放过误配',d:'盲审分歧',diff:'两方法相异',yes:'主方法接受',no:'主方法拒绝',tp:'正确接受',tn:'正确拒绝'};
const idList=['q','split','source','vote','m','c','mode'];
const v=id=>$(id).value;
function addOptions(id,labels){for(const [value,label] of Object.entries(labels))$(id).add(new Option(label,value))}
addOptions('vote',Object.fromEntries(Object.entries(votes).map(([k,t])=>[k,k+' · '+t])));
addOptions('m',names);addOptions('c',names);addOptions('mode',modes);
function node(tag,parent,cls,txt){
 const el=document.createElement(tag);
 if(cls)el.className=cls;
 if(txt!=null)el.textContent=txt;
 parent.append(el);return el
}
function btn(parent,cls,label,fn){let b=node('button',parent,cls,label);b.onclick=fn;return b}
function accepted(r,m){return r[m+'_accept']==='1'}
function classify(r,m){
 const a=accepted(r,m);
 if(r.vote==='Y')return a?'tp':'fn';
 if(r.vote==='N')return a?'fp':'tn';
 if(r.vote==='X')return a?'x':'blocked';
 return r.vote==='D'?'d':'u';
}
const outcomes={...modes,blocked:'拦下误配',u:'待定'};
const colors={tp:'ok',tn:'ok',fp:'bad',fn:'bad',x:'warn'};
const splitName=r=>r.split==='test'?'历史':r.split==='public'?'补充':'留出';
const uid=r=>r.split+'|'+r.key;
const srcName=s=>s==='real'?'真实原文':s==='generated'?'合成原文':s;
function sources(){
 const previous=v('source');
 $('source').replaceChildren(new Option('全部来源',''));
 const choices=[...new Set(rows.filter(r=>!v('split')||v('split')===r.split||(v('split')==='cross'&&r.split!=='test')).map(r=>r.source).filter(Boolean))].sort();
 for(const x of choices)$('source').add(new Option(srcName(x),x));
 if(choices.includes(previous))$('source').value=previous;
}
const badge=(el,t,c='')=>node('span',el,'pill '+c,t);
let selected='',filtered=[],pos=0;
function show(idx){
 if(idx<0||idx>=filtered.length)return;
 pos=idx;
 const r=filtered[idx]; selected=uid(r);
 const list=$('list'),item=list.children[idx];
 list.querySelector('.active')?.classList.remove('active');
 item.classList.add('active');
 const box=item.getBoundingClientRect(),bounds=list.getBoundingClientRect();
 if(box.top<bounds.top)list.scrollTop+=box.top-bounds.top;
 if(box.bottom>bounds.bottom)list.scrollTop+=box.bottom-bounds.bottom;
 const a=$('detail');a.replaceChildren();
 const top=node('div',a,'pager'),hd=node('div',top,'flex');
 node('h2',hd,'','#'+r.no+'　'+r.actor);
 badge(hd,splitName(r));if(r.source)badge(hd,srcName(r.source));
 const nav=node('div',top,'flex');
 btn(nav,'','上一条',()=>show(pos-1)).disabled=idx===0;
 node('span',nav,'small',(idx+1)+' / '+filtered.length);
 btn(nav,'','下一条',()=>show(pos+1)).disabled=idx===filtered.length-1;
 node('div',a,'ids',[r.id,r.book,r.group].filter((s,i,arr)=>s&&arr.indexOf(s)===i).join('　·　'));
 const outcome=node('div',a,'outcome');
 for(const k of [v('m'),v('c')]){
   const left=node('div',outcome,'flex');
   node('strong',left,'',names[k]);node('span',left,'',accepted(r,k)?'接受':'拒绝');
   badge(left,outcomes[classify(r,k)],colors[classify(r,k)])
 }
 btn(outcome,'push','查看原文 ↓',()=>$('sourceText').scrollIntoView({block:'start'}));
 const pair=node('div',a,'pair');
 for(const [label,val] of [['参考活动名',r.g],['SFT 候选名',r.p]]){
   const s=node('section',pair);node('span',s,'kicker',label);node('p',s,'',val)
 }
 const audit=node('div',a,'votes');
 node('strong',audit,'','AI 合议');badge(audit,r.vote+' · '+votes[r.vote],r.vote==='Y'?'ok':r.vote==='N'?'bad':'warn');
 const message=({D:'两次判断不同，暂不计入二分类评估。',X:'事件错配，单独检查是否被放过。',U:'证据不足，需另行复核。'})[r.vote];
 if(message)node('span',audit,'muted',message);
 const reasons=node('div',a,'note');
 for(const k of ['a','b']){
   const ln=node('div',reasons,'judgment');
   node('strong',ln,'','盲审 '+k.toUpperCase()+' · '+votes[r[k]]);
   node('span',ln,'',r['reason_'+k]||'未记录单独理由。')
 }
 const title=node('div',a,'title');node('h3',title,'','各方法判定');node('span',title,'small','Kev 采用原始 logit 分差，分数达到阈值时接受');
 const table=node('table',node('div',a,'table')),head=node('tr',node('thead',table));
 for(const t of ['方法','分数','阈值','判定','对照 AI 票'])node('th',head,'',t);
 const tbody=node('tbody',table);
 for(const k of new Set([v('m'),v('c'),...Object.keys(names)])){
   const tr=node('tr',tbody,k===v('m')?'primary':k===v('c')?'comparison':'');
   const result=classify(r,k);
   node('td',tr,'',names[k]);
   node('td',tr,'num',r[k+'_score']||'—');node('td',tr,'num',r[k+'_threshold']||'—');
   node('td',tr,'',accepted(r,k)?'接受':'拒绝');
   badge(node('td',tr),outcomes[result],colors[result]);
 }
 node('p',a,'small hint','绿色边线为主方法，蓝色边线为对照方法。各方法的分数尺度不同，请按各自阈值判断。');
 const topText=node('div',a,'title');topText.id='sourceText';
 node('h3',topText,'','原文切块全文');
 btn(topText,'','返回活动名 ↑',()=>a.scrollIntoView({block:'start'}));
 node('p',a,'small','不同方法选用的输入窗口不完全相同。以下全文仅用于核对事件和上下文。');
 node('div',a,'passage',texts[r.split][r.id]);
}
function refresh(){
 const q=v('q').trim().toLowerCase(),key=q.replace(/^#/,''),m=v('m'),c=v('c');
 const subset=rows.filter(r=>(!v('split')||r.split===v('split')||(v('split')==='cross'&&r.split!=='test'))&&(!v('source')||r.source===v('source'))&&(!v('vote')||v('vote').includes(r.vote))&&(!q||(/^\d+$/.test(key)?Number(r.no)===Number(key):[r.no,r.actor,r.id,r.key,r.g,r.p,r.book,r.group,r.reason_a,r.reason_b].join(' ').replace(/\s+/g,' ').toLowerCase().includes(q))));
 function matches(r,mode){
   if(mode==='all')return true;
   if(mode==='diff')return accepted(r,m)!==accepted(r,c);
   if(mode==='yes'||mode==='no')return accepted(r,m)===(mode==='yes');
   return classify(r,m)===mode;
 }
 const flags=$('flags');flags.replaceChildren();
 for(const mode of ['all','fp','fn','x','d','diff']){
   const n=subset.filter(r=>matches(r,mode)).length;
   btn(flags,v('mode')===mode?'on':'',modes[mode]+' '+n,()=>{$('mode').value=mode;refresh()});
 }
 filtered=subset.filter(r=>matches(r,v('mode')));
 $('count').textContent='显示 '+filtered.length+' / '+rows.filter(r=>!v('split')||r.split===v('split')||(v('split')==='cross'&&r.split!=='test')).length+' 对　·　'+names[m]+' 对照 '+names[c];
 const list=$('list');list.replaceChildren();
 filtered.forEach((r,i)=>{
   const b=btn(list,'row','',()=>show(i)),line=node('div',b,'flex'),o=classify(r,m);
   node('b',line,'','#'+r.no);node('span',line,'muted',splitName(r)+' · '+r.vote);
   node('span',line,'push');badge(line,outcomes[o],colors[o]);
   node('span',b,'text',r.p);b.title=r.actor+' · '+r.p;
 });
 $('empty').hidden=filtered.length>0;$('detail').hidden=!filtered.length;
 if(filtered.length)show(Math.max(0,filtered.findIndex(r=>uid(r)===selected)));
}
let prevM='__WIN__',prevC='nli';
function reset(){
 for(const id of idList)$(id).value='';
 $('m').value=prevM='__WIN__';$('c').value=prevC='nli';$('mode').value='all';$('split').value='cross';sources();selected='';$('list').scrollTop=0;refresh();
}
for(const id of idList)$(id).addEventListener(id==='q'?'input':'change',()=>{
 if(id==='split')sources();
 if(v('m')===v('c')){if(id==='m')$('c').value=prevM;else $('m').value=prevC}
 prevM=v('m');prevC=v('c');refresh()
});
$('reset').onclick=reset;
document.addEventListener('keydown',e=>{
 if(e.altKey||e.ctrlKey||e.metaKey||/^(INPUT|SELECT|TEXTAREA)$/.test(e.target.tagName))return;
 if(e.key==='ArrowUp'||e.key==='ArrowDown'){e.preventDefault();show(pos+(e.key==='ArrowUp'?-1:1))}
});
reset();
</script>
</body></html>"""


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Build the standalone comparison audit.')
    parser.add_argument('--details', type=Path, default=HERE / ('all_details.csv' if (HERE/'all_details.csv').exists() else 'details.csv'))
    parser.add_argument('--out', type=Path, default=HERE / 'review.html')
    args = parser.parse_args()
    args.out.write_text(PAGE.replace('__WIN__',MAIN).replace('__DATA__', prepare(args.details)), encoding='utf-8')
    print(args.out, args.out.stat().st_size)


