"""Replay the original 4B epoch-3 test split with fixed scores and rules. No generation or tuning."""
from pathlib import Path
import sys,os,csv,json,hashlib,math
from collections import Counter,defaultdict
import numpy as np
here=Path(__file__).resolve().parent
out=here.parent
v2=out/'kev_v2'
pilot=out/'kev_pilot'
sft=out/'sft_refined_4b_B_2173ed7'
sys.path[:0]=[str(v2),str(pilot)]
from select_round import old_forward,read,sha,jl,csvrows,metrics
from apply_scores import apply
from evaluate_round import compare
import replay as rp
from replay import adj
os.chdir(v2)
def save(name,obj):
 (here/name).write_text(json.dumps(obj,ensure_ascii=False,indent=1,allow_nan=False),encoding='utf8')
def output(name,rows):
 rp.write_csv(here/name,rows)
def run():
 conf=read(sft/'evaluations/test/epoch-3/config.json')
 assert conf['epoch']==3 and conf['adapter_sha256']==read(sft/'best_checkpoint.json')['adapter_sha256']==read(out/'cross_all/config_public.json')['adapter_sha256']
 locked=read('frozen_v2.json')
 assert locked['kev_v2']['threshold']==1.4375 and locked['kev_v2']['epoch']==1 and locked['nli']['threshold']==0.8625534176826477
 candpath=pilot/'data/real.jsonl'
 pairs=[x for x in csvrows(pilot/'per_candidate.csv')if x['split']=='test']
 old={r['key']:r for r in csvrows('details.csv')if r['split']=='test'}
 f=old_forward('test')
 e1=read('run/e1.json');e2=read('run/e2.json')
 assert len(pairs)==len(f)==213 and set(f)==set(old)
 choices=['nli','kev_v2','guard_v2']
 decisions=defaultdict(list);pairout=[]
 for row in pairs:
  key=row['key'];prev,q,ns,rev,_=f[key]
  pred=apply(dict(key=key,kev1=prev,qwen_ab=q[0],qwen_ba=q[1],e1=e1[key],e2=e2[key]))
  pred['nli']=int(ns>=locked['nli']['threshold'])
  assert pred['guard_v2']==int(e1[key]>=1.4375 and min(q)>=.5)
  assert old[key]['vote']==row['vote']
  for m in choices:
   assert pred[m]==int(old[key][m+'_accept'])
   if pred[m]:
    decisions[m].append(key)
    if row['vote']=='Y':decisions[m+'_confirmed'].append(key)
  pairout.append({k:row[k] for k in ('id','key','group','source','book','actor','g','p','a','b','vote')}|dict(nli_score=ns,kev_logit_diff=e1[key],qwen_ab=q[0],qwen_ba=q[1],**{m+'_accept':pred[m]for m in choices}))
 original=read('decisions.json')
 for n,ls in decisions.items():assert sorted(ls)==sorted(original[n])
 save('decisions.json',decisions)
 rp.regression()
 rp.replay(candpath,here/'decisions.json',here)
 idx,preds,table,ac=rp.load_inputs(candpath,here/'decisions.json')
 assert all(p['epoch']==3 and p['temperature']==.7 for p in preds)
 for r in pairout:r['genre']=idx[r['id']]['genre']
 output('pairs_213.csv',pairout)
 base_roster=[('all','全部'),('real','真实文本'),('generated','生成文本')]
 groups=[(a,b,{k for k,r in idx.items()if a=='all' or r['source']==a})for a,b in base_roster]
 for src,label in base_roster[1:]:
  for genre,count in Counter(x['genre']for x in idx.values()if x['source']==src).most_common():
   groups.append((src+'_'+genre,label+' / '+genre,{k for k,r in idx.items()if r['source']==src and r['genre']==genre}))
 classout=[]
 for group,title,keys in groups:
  ds=[r for r in pairout if r['id'] in keys]
  for m in choices:
   a=metrics(ds,{r['key']:r[m+'_accept']for r in ds},1)
   classout.append(dict(scope=group,label=title,docs=len(keys),pair_docs=len(set(r['id']for r in ds)),method=m,**a,recall=a['tp']/a['pos'] if a['pos'] else None))
   if group=='all':
    row=next(r for r in csvrows('metrics.csv')if r['split']=='test' and r['method']==m)
    for fld,val in a.items():assert math.isclose(float(row[fld]),val,abs_tol=1e-13)
 output('acceptance.csv',classout)
 cis=[r for r in compare('test',pairs,{m:ac[m]for m in choices}|{'nli_both':{r['key']for r in old.values()if r['nli_both_accept']=='1'}})if r['baseline']=='nli' and r['method']in choices]
 output('acceptance_paired.csv',cis)
 # Check against the historical replay and decompose the changing edge attributes.
 olddata={(r['method'],r['variant'],r['source'],r['metric']):r for r in csvrows(v2/'replay/replay.csv')}
 for r in csvrows(here/'replay.csv'):
  assert olddata[r['method'],r['variant'],r['source'],r['metric']]==r
 src={x['id']:x for x in preds}
 totals=defaultdict(Counter);perdoc=defaultdict(dict);variants={}
 fields=['overall','person','activity','activity_name','edge_only','travel','travel_info','travel_mode','travel_duration','time','content']
 for r in csvrows(here/'replay_rows.csv'):
  rid=r['id'];p=src[rid];ss=p['scores'];orig=ss['metrics']
  v=r['variant'];m=r['method']
  oldtp={k:orig[k]['tp']for k in fields}
  add=int(r['activity_name_delta_tp']);edge=int(r['edge_only_delta_tp'])
  md=dur=0
  if r['instance_edges']:
   hits=json.loads(r['instance_edges'])
   pc=json.loads(p['raw_output'])['chains'] if ss['json_valid']else []
   gc=p['gold']['chains']
   for pi,ei,gi,gj,correct in hits:
    a=pc[pi]['edges'][ei];b=gc[gi]['edges'][gj]
    mode,dt=[int(a[k] is not None and adj.norm(a[k])==adj.norm(b[k])) for k in ['travel_mode','travel_duration']]
    assert mode+dt==correct
    md+=mode;dur+=dt
   md-=oldtp['travel_mode'];dur-=oldtp['travel_duration']
  assert md+dur==int(r['travel_info_delta_tp'])
  changes=dict(overall=add+edge+md+dur,person=0,activity=add,activity_name=add,edge_only=edge,travel=edge+md,travel_info=md+dur,travel_mode=md,travel_duration=dur,time=dur,content=add+md+dur)
  assert int(r['overall_delta_tp'])==changes['overall']
  variants[m,v]=True
  perdoc[rid][m,v]=int(r['overall_tp'])
  for group,title,keys in groups:
   if rid not in keys:continue
   for field in fields:
    values=orig[field];tp=values['tp']+changes[field]
    assert 0<=tp<=min(values['predicted'],values['gold'])
    totals[group,title,m,v,field].update(tp=tp,predicted=values['predicted'],gold=values['gold'],added=changes[field],docs=1,valid=int(ss['json_valid']))
 rows=[]
 for (group,title,m,v,field),c in totals.items():
  d=c['predicted']+c['gold']
  rows.append(dict(scope=group,label=title,method=m,variant=v,metric=field,**c,precision=c['tp']/c['predicted'] if c['predicted']else None,recall=c['tp']/c['gold'] if c['gold']else None,f1=2*c['tp']/d if d else None,delta_pp=200*c['added']/d if d else None))
 output('all_metrics.csv',rows)
 # Resample paired source groups, keeping all observations from the same source together.
 bootstrap=[]
 for group,title,keys in groups[:3]:
  groupset=sorted(set(idx[rid]['split_group'] for rid in keys))
  for method,baseline,tag in [(('guard_v2','name_instance'),('nli','name_instance'),'joint_minus_nli'),(('guard_v2','name_instance'),('baseline','strict'),'joint_minus_strict'),(('guard_v2_confirmed','name_instance'),('nli_confirmed','name_instance'),'confirmed_joint_minus_nli')]:
   mat=np.zeros((len(groupset),2),dtype=np.int64)
   for rid in keys:
    counts=src[rid]['scores']['metrics']['overall']
    mat[groupset.index(idx[rid]['split_group'])]+=[perdoc[rid][method]-perdoc[rid][baseline],counts['predicted']+counts['gold']]
   n=len(groupset);w=np.random.default_rng(122827).multinomial(n,[1/n]*n,size=10000)
   dif,den=(w@mat).T
   lo,hi=np.quantile(200*dif[den>0]/den[den>0],[.025,.975])
   bootstrap.append(dict(scope=group,groups=n,comparison=tag,delta_pp=200*mat[:,0].sum()/mat[:,1].sum(),lo_pp=lo,hi_pp=hi))
 output('overall_paired.csv',bootstrap)
 save('audit.json',dict(test_sha=conf['test_sha256'],adapter=conf['adapter_sha256'],predictions_sha=sha(sft/'raw_test_epoch3/temperature_0.7.jsonl'),locked=sha('frozen_v2.json'),n=len(src),votes=Counter(r['vote']for r in pairout),docs_with_pairs=len(set(r['id']for r in pairout)),valid=sum(r['scores']['json_valid']for r in preds),selection='unchanged',agreement='all decisions and replay summary match'))
 print('verified',len(preds),'docs',len(pairout),'pairs',len(rows),'metric rows',len(groups),'scopes')
if __name__=='__main__':run()