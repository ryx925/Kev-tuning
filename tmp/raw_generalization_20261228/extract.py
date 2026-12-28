from pathlib import Path
from collections import Counter,defaultdict
import hashlib,csv,json,shutil
HERE=Path(__file__).resolve().parent
P=HERE.parents[1]/'outputs';T=P/'raw_generalization_20261228'
old=P/'sft_cross_genre';new=P/'cross_all';kev=P/'kev_next'
base=T/'01_SFT原件';main=T/'02_逐篇对照';meta=T/'04_分组与来源'
for x in [base,main,meta]:x.mkdir(exist_ok=True,parents=True)
def read(p):return json.loads(p.read_bytes())
def jl(p):return [json.loads(l)for l in p.read_bytes().splitlines() if l]
def rows(p):
 with p.open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def sha(v):return hashlib.sha256(v).hexdigest()
def copy(src,folder,name=None):
 folder.mkdir(exist_ok=True,parents=True);d=folder/(name or src.name);shutil.copyfile(src,d)
 assert sha(src.read_bytes())==sha(d.read_bytes())
 mapping.append({'交付文件':d.relative_to(T).as_posix(),'原文件':src.relative_to(P.parent).as_posix(),'字节数':d.stat().st_size,'SHA256':sha(src.read_bytes())})
def csvsave(p,rs):
 with p.open('w',encoding='utf-8-sig',newline='')as f:
  w=csv.DictWriter(f,fieldnames=rs[0]);w.writeheader();w.writerows(rs)
def js(o):return json.dumps(o,ensure_ascii=False,separators=(',',':'),allow_nan=False)
def out(p,rs):
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',encoding='utf8',newline='\n')as f:
  for r in rs:f.write(js(r)+'\n')
def idx(rs):
 m={x['id']:x for x in rs};assert len(m)==len(rs);return m
mapping=[]
a=base/'原测试_200';b=base/'公开补充_515'
parts=[('generalization','原测试',a,old/'predictions.jsonl',old/'input/generalization/test.jsonl',old/'input/generalization/inputs.jsonl',old/'inference_config.json',old/'input/generalization/index.csv',200),
 ('public','公开补充',b,new/'pred_public.jsonl',new/'input/supplemental/public_515.jsonl',new/'inputs_public.jsonl',new/'config_public.json',new/'input/supplemental/index_515.csv',515)]
system=new/'input/system_prompt.txt';user=P/'sft_refined_4b_B_2173ed7/user_prompt.txt'
copy(system,base);copy(user,base);copy(new/'continuous_public_48.json',b)
for p in ['scores.jsonl','per_item.csv','groups.csv','coverage.csv','metrics.csv','summary.json','audit.json','input_audit.json']:copy(new/'scores'/p,base/'原始计分')
copy(kev/'SFT泛化汇总.csv',meta)
for p in (new/'input/sources').glob('*'):
 if p.is_file():copy(p,meta/'sources')
for p in ('manifest.json','overlap_check.json'):copy(new/'input'/p,meta)
s=idx(rows(new/'scores/per_item.csv'));scores=idx(jl(new/'scores/scores.jsonl'))
credits=idx(rows(new/'input/sources/attribution_715.csv'))
votes=[v for v in rows(kev/'all_details.csv')if v['split']in('external','public')]
pairs=defaultdict(list)
for r in votes:pairs[r['id']].append(r)
assert len(votes)==841 and len(pairs)==350 and set(pairs)<=set(s)
all_docs={};bylabel=defaultdict(list);adapters=set();raws={};noders=[];edgers=[]
lookup={};raw_bytes={}
for tag,title,folder,pred,ref,inputs,config,index,n in parts:
 for f in [pred,ref,inputs,config,index]:copy(f,folder)
 conf=read(config)
 for k,v in [('inputs_sha256',inputs),('user_sha256',user),('system_sha256',system)]:assert conf[k]==sha(v.read_bytes()),k
 adapters.add(conf['adapter_sha256'])
 ps=idx(jl(pred));gs=idx(jl(ref));xs=idx(jl(inputs));ix=idx(rows(index))
 assert len(ps)==n and set(ps)==set(gs)==set(xs)==set(ix)=={k for k,v in s.items()if v['partition']==tag}
 for line,(k,pr)in enumerate(ps.items(),1):
  assert k not in all_docs and gs[k]['text']==xs[k]['text']
  assert credits[k]['待标注正文SHA256']==sha(xs[k]['text'].encode('utf8')),k
  assert ix[k]['genre']==s[k]['genre']==credits[k]['采样组']
  assert scores[k]['json_valid']==bool(int(s[k]['json_valid']))
  assert int(s[k]['new_tokens'])==pr['new_tokens'] and int(s[k]['prompt_tokens'])==pr['prompt_tokens']
  assert all(x['book']==ix[k]['genre']and x['split']==('external'if tag=='generalization'else 'public') for x in pairs[k])
  raw=pr['raw_output']
  stat='解析失败'if s[k]['error']=='json_parse'else '结构无效'if s[k]['error']=='schema'else '空链' if s[k]['pred_status']=='empty'else '非空链'
  assert isinstance(raw,str)
  doc=dict(id=k,partition=tag,genre=ix[k]['genre'],source_code=ix[k]['source_code'],text=xs[k]['text'],reference={'chains':gs[k]['chains']},raw_output=raw,
           generation={f:v for f,v in pr.items() if f not in ('id','raw_output')},
           evaluation={f:v for f,v in scores[k].items()if f!='id'},error=s[k]['error']or None,pair_keys=[r['key']for r in pairs[k]],prediction_file=(folder/pred.name).relative_to(T).as_posix(),prediction_line=line)
  all_docs[k]=doc
  raws[k]=pr
  lookup[k]=(title,line,stat)
  for side,chains in [('reference',gs[k]['chains']),('prediction',json.loads(raw)['chains']if scores[k]['json_valid']else [])]:
   for ci,c in enumerate(chains):
    for label,items in [('nodes',noders),('edges',edgers)]:
     for j,y in enumerate(c[label]):items.append(dict(id=k,partition=tag,genre=ix[k]['genre'],side=side,chain_index=ci,item_index=j,person=c['person'],**y))
 for v in pred.read_bytes().splitlines():
  if v:raw_bytes[json.loads(v)['id']]=v
assert len(adapters)==1 and len(s)==715 and set(all_docs)==set(s)==set(scores)==set(credits)
coverage=rows(new/'scores/coverage.csv')
sorted_docs=[];tab=[];pindex=[];names=Counter();wide=[]
for i,k in enumerate(sorted(all_docs),1):
 doc=all_docs[k];r=s[k];mm=scores[k]['metrics'];pr=raws[k]
 title,line,stat=lookup[k]
 row=[k,title,r['genre'],r['source_code'],stat,int(r['overall_tp']),int(r['overall_predicted']),int(r['overall_gold']),float(r['overall_f1']),int(r['word_count']),int(r['ref_nodes']),int(r['pred_nodes']),int(r['ref_edges']),int(r['pred_edges']),int(r['prompt_tokens']),int(r['new_tokens']),len(pairs[k]),int(r['graph_issue']),r['engine'],int(r['batch_size']),int(r['batch_seed']),line,i]
 row.extend([float(r[m+'_f1'])for m in ('person','activity','travel','time','chain_order','content','edge_only','travel_mode','travel_duration','travel_info','activity_name','edge_unscoped','activity_name_unscoped')]);tab.append(row);names[stat]+=1
 sorted_docs.append(doc);bylabel[r['genre']].append(doc)
 pindex.append(dict(id=k,partition=doc['partition'],genre=r['genre'],source_code=r['source_code'],joined_line=i,raw_file=doc['prediction_file'],raw_line=line,raw_output_sha256=sha(pr['raw_output'].encode('utf8')),error=r['error'],pair_count=len(pairs[k])))
 for x in pairs[k]:
  wide.append([k,title,r['genre'],x['actor'],x['g'],x['p'],x['vote'],*[('接受' if x[n+'_accept']=='1'else '拒绝')for n in ('nli','E3_10','E2_tight','E8')],*[float(x[n+'_score'])for n in ('nli','E3_10','E2_tight','E8')],x['a'],x['b'],x['reason_a']or None,x['reason_b']or None,x['key']])
 for metric,val in mm.items():
  for label in ['tp','predicted','gold','precision','recall','f1']:assert abs(float(r[metric+'_'+label])-val[label])<1e-12
assert len(wide)==841
headers=['样本 ID','分区','文体','来源代码','输出状态','命中数','预测数','参考数','整体 F1','原文词数','参考节点','预测节点','参考边','预测边','提示词元','生成词元','异名对数','图结构异常','推理方式','批大小','批次种子','原预测行号','合并行号','人物 F1','活动 F1','出行 F1','时间 F1','链顺序 F1','内容 F1','相邻边 F1','出行方式 F1','出行时长 F1','出行属性 F1','活动名 F1','不限人物边 F1','不限人物活动名 F1']
csvsave(main/'行号索引.csv',pindex)
csvsave(main/'逐篇索引.csv',[dict(zip(headers,t)) for t in tab])
out(main/'逐篇对照_715.jsonl',sorted_docs)
(main/'原始预测_715.jsonl').write_bytes(b''.join(raw_bytes[k]+b'\n'for k in sorted(all_docs)))
assert jl(main/'原始预测_715.jsonl')==[raws[k]for k in sorted(raws)]
out(main/'无效输出_15.jsonl',[r for r in sorted_docs if r['error']])
out(main/'活动节点.jsonl',sorted(noders,key=lambda r:r['id']));out(main/'有向边.jsonl',sorted(edgers,key=lambda r:r['id']))
for name,docs in bylabel.items():out(main/'按文体'/f'{name}_{len(docs)}.jsonl',docs)
assert len(noders)==4479+4756 and len(edgers)==2591+2341
assert sum(r['error']is not None for r in sorted_docs)==15
assert [sum(t[c]for t in tab)for c in (5,6,7)]==[3464,16459,17759]
assert sum(len(d['pair_keys'])for d in sorted_docs)==841
csvsave(meta/'原件来源与校验.csv',mapping)
(HERE/'records.json').write_text(js(dict(headers=headers,records=tab,pairs=wide,coverage=coverage)),encoding='utf8')
print('Documents',len(all_docs),names,'nodes',len(noders),'edges',len(edgers),'pairs',len(wide),'invalid',[(r['id'],r['error'])for r in sorted_docs if r['error']])
print('First ID with Kev',next(r['id']for r in sorted_docs if r['pair_keys']))
