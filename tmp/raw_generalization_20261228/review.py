from pathlib import Path
import csv,json,re
from collections import defaultdict
HERE=Path(__file__).resolve().parent
P=HERE.parents[1]/'outputs';T=P/'raw_generalization_20261228'
html=(P/'cross_all/review.html').read_text(encoding='utf8')
pre,raw=html.split('<script type="application/json" id="payload">');raw,post=raw.split('</script>',1)
db=json.loads(raw)
with (P/'kev_next/all_details.csv').open(encoding='utf-8-sig',newline='')as f:
 pairs=[r for r in csv.DictReader(f) if r['split'] in ['external','public']]
v=defaultdict(list)
methods=[k[:-7] for k in pairs[0] if k.endswith('_accept')]
priority=['nli','E3_10','E2_tight','E8','E0','E3_10_mid']
db['methods']=priority+[m for m in methods if m not in priority]
assert all(m in methods for m in priority)
for r in pairs:
 v[r['id']].append(dict(key=r['key'],actor=r['actor'],g=r['g'],p=r['p'],a=r['a'],b=r['b'],vote=r['vote'],ra=r['reason_a'],rb=r['reason_b'],scores=[[r[m+'_score'],r[m+'_threshold'],r[m+'_accept']] for m in db['methods']]))
joined={a['id']:a for a in map(json.loads,(T/'02_逐篇对照/逐篇对照_715.jsonl').read_bytes().splitlines())}
assert len(db['rows'])==len(joined)==715
for i,r in enumerate(db['rows'],1):
 d=joined[r['id']]
 assert r['raw']==d['raw_output']and r['ref']==d['reference']and r['text']==d['text']
 assert r['id']==sorted(joined)[i-1] and set(d['pair_keys'])=={z['key'] for z in v[r['id']]}
 r['pairs']=v[r['id']];r['s']['npairs']=len(r['pairs']);r['line']=d['prediction_line'];r['file']=d['prediction_file'];r['num']=i
assert sum(len(r['pairs'])for r in db['rows'])==841
pre=pre.replace('跨来源活动链 · 公开样本复核','跨文体泛化原始结果').replace('<button data-tab="source">','<button data-tab="pairs">Kev 与 NLI</button><button data-tab="source">')
pre=pre.replace('原始 JSON','原始输出').replace('查找 ID、标题或原文','查找 ID、原文或活动名')
pre=pre.replace('</style>',"""
#panel.pairs{grid-template-columns: minmax(0,1fr)}
#panel.pairs .chain{border-left:4px solid #a5b6c2}
#panel.pairs .chain.good{border-left-color:#148275}
#panel.pairs .chain.bad{border-left-color:#b14320}
#panel.pairs .chain p{margin:4px 0}
#panel.pairs .chain .name{font-size:15px;font-weight:650}
#panel.pairs table{max-width:980px;margin-top:10px;font-size:13px}
#panel.pairs th{font-weight:500}
#panel.pairs td,#panel.pairs th{padding:7px 10px}
#panel.pairs tr:first-child td{font-weight:400;color:inherit}
#panel.pairs details{margin-top:8px}
#panel.pairs summary{color:var(--teal);cursor:pointer;font-size:13px}
#panel.pairs .kbd{color:#536d80;font:12px Consolas,monospace}
#panel.pairs .issue{color:var(--red);background:#fff5ed}
#panel.pairs .muted{font-size:13px}
#panel .trace{background:#edf4f8;color:#304e68;font-size:12px;overflow-wrap:anywhere;padding:10px 15px}
#panel.pairs h3{z-index:2}
#panel.pairs .sub{font-size:13px;font-weight:400;color:var(--sub)}
@media(max-width:780px){#panel.pairs table{font-size:12px}}
</style>""")
post=post.replace("const filters={","""const filters={
  haspair:['含异名活动对',s=>s.npairs>0],
  parse_error:['JSON 解析失败',s=>s.error==='json_parse'],
  schema_error:['输出结构无效',s=>s.error==='schema'],""")
post=post.replace("overall:'整体',","overall:'整体',travel:'出行',").replace("toFixed(1)+'%'","toFixed(2)+'%'")
post=post.replace("tab=location.hash?'compare':'summary'","tab=location.hash?'compare':'summary'")
post=post.replace("b.append(el('pre',r.raw));","""b.append(el('div',r.file+'　原文件第 '+r.line+' 行，合并第 '+r.num+' 行'+(s.error?'　'+s.error:''),'trace'));
    b.append(el('pre',r.raw));""")
post=post.replace("}else if(tab==='scores')details(s);","""}else if(tab==='pairs')drawPairs(r);
  else if(tab==='scores')details(s);""")
post=post.replace("[r.id,r.title,r.text].some","[r.id,r.title,r.text,...r.pairs.flatMap(z=>[z.actor,z.g,z.p,z.key])].some")
post=post.replace("function show(id,scroll){","""
const meanings={Y:'接受',N:'拒绝',X:'上游错配',D:'两票分歧',U:'存疑'};
const display={nli:'NLI 原基线',E3_10:'E3 常规',E2_tight:'E2 严格',E3_10_mid:'E3 中间',E8:'E8 补充',E0:'E0 上轮'};
function drawPairs(r){
 const panel=box('已对齐的异名活动','',r.pairs.length+' 对');
 if(!r.pairs.length){
   panel.append(el('p',r.s.error?'本篇原始输出无效，没有进入名称复核。':'本篇没有满足条件的异名活动对。可用左侧“含异名活动对”筛选。','tip'));return;
 }
 panel.append(el('div','仅 Y 和 N 用于改写判定评分。NLI 为单向蕴含分数，Kev 为原始分差，达到各自阈值时接受。橙色标出与共识票不一致的判断。','trace'));
 for(const z of r.pairs){
   const a=el('div',null,'chain '+(z.vote==='Y'?'good':z.vote==='N'?'bad':''));
   a.append(el('div',z.key,'kbd'),el('p',z.actor+'　　'+z.vote+'　'+meanings[z.vote],'name'));
   a.append(el('p','参考活动　'+z.g),el('p','SFT 候选　'+z.p));
   a.append(el('div','复核 A　'+z.a+(z.ra?'　'+z.ra:'')+'　　 复核 B　'+z.b+(z.rb?'　'+z.rb:''),'muted'));
   const tbl=(start,end)=>{
    const table=el('table');tr(table,['方法','原分数','阈值','判定'],'th');
    for(let i=start;i<end;i++){
     const [s,t,d]=z.scores[i],m=db.methods[i],ok=d==='1';
     tr(table,[display[m]||m,s,t,ok?'接受':'拒绝']);
     if((z.vote==='Y'&&!ok)||(z.vote==='N'&&ok))table.lastChild.lastChild.className='issue';
    }return table;
   };
   a.append(tbl(0,6));const extra=el('details');
   extra.append(el('summary','查看全部 '+db.methods.length+' 个实验工作点'),tbl(6,db.methods.length));a.append(extra);panel.append(a);
 }
}
function show(id,scroll){""")
post=post.replace("if(status(s))$('meta')","$('meta').append(el('span','异名 '+r.pairs.length+' 对'));if(status(s))$('meta')")
post=post.replace("if(!r){box", "if(!r){box")
assert 'drawPairs(r);' in post and 'data-tab="pairs"'in pre
data=json.dumps(db,ensure_ascii=False,separators=(',',':')).replace('&',r'\u0026').replace('<',r'\u003c').replace('>',r'\u003e')
page=pre+'<script type="application/json" id="payload">'+data+'</script>'+post
(T/'逐篇复核.html').write_text(page,encoding='utf8')
print('review',len(db['rows']),len(db['methods']),len(page))
test=page.replace('</body>',"""<script>
let z=[];
for(let k of ['haspair','parse_error','schema_error','invalid','graph_issue']){
 $('status').value=k;refresh();z.push([k,visible.length]);}
$('reset').click();
$('search').value='X0113';refresh();document.querySelector('[data-tab="json"]').click();
z.push(['invalid',document.querySelector('#panel .pred pre').textContent===visible[0].raw]);
$('search').value='X0005';refresh();document.querySelector('[data-tab="pairs"]').click();
z.push(['pairs',document.querySelectorAll('#panel .chain').length]);
$('tag').textContent=JSON.stringify(z);
</script></body>""")
(HERE/'testreader.html').write_text(test,encoding='utf8')
