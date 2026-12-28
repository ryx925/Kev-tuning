"""Select on validation only. Store all per-item scores and the frozen decision rule."""
from review import *
import numpy as np,math,hashlib
from collections import defaultdict
def read(p):return json.loads(Path(p).read_bytes())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False))
def ratio(a,b):return a/b if b else None
def metrics(ds,p,t):
 c=Counter((x['y'],int(p[x['key']]>=t)) for x in ds)
 tp,fn,fp,tn=c[1,1],c[1,0],c[0,1],c[0,0]
 assert tp+fn+fp+tn==len(ds)
 return dict(n=len(ds),positives=tp+fn,negatives=tn+fp,tp=tp,fn=fn,fp=fp,tn=tn,frr=ratio(fn,tp+fn),fpr=ratio(fp,tn+fp),f1=ratio(2*tp,2*tp+fp+fn),precision=ratio(tp,tp+fp))
def boot(ds,m1,m2,name,against):
 groups=sorted({x['group'] for x in ds})
 sums=[]
 for g in groups:
  subset=[r for r in ds if r['group']==g]
  a,b=[metrics(subset,p,t) for p,t in (m1,m2)]
  sums.append([a['positives'],a['negatives'],a['fn']-b['fn'],a['fp']-b['fp']])
 rng=np.random.default_rng(1227)
 a=np.array(sums)
 z=a[rng.integers(0,len(a),(5000,len(a)))].sum(1)
 out=[]
 for i,f in enumerate(['frr','fpr']):
  ok=z[:,i]>0
  lo,hi=np.percentile(z[ok,i+2]/z[ok,i],[2.5,97.5])
  out.append(dict(method=name,vs=against,metric=f,groups=len(groups),diff=a[:,i+2].sum()/a[:,i].sum(),low=lo,high=hi,valid=int(ok.sum())))
 return out
def tune(dev,path_grid,cap):
 rows_=[]
 for method,opts in path_grid.items():
  cand=[]
  for epoch,p in opts.items():
   ts=sorted(set(p[r['key']] for r in dev)|{1.000001}) if method!='exact' else [1.0]
   valid=[]
   for t in ts:
    a=metrics(dev,p,t)
    if a['fpr']<=cap:valid.append((a['fn'],a['fp'],epoch,-t,a))
   fn,fp,_,nt,a=min(valid,key=lambda z:z[:4])
   cand.append((fn,fp,epoch,nt))
   rows_.append(dict(method=method,cap=cap,epoch=epoch,threshold=-nt,**a))
  best=min(cand)[2]
  for r in rows_:
   if r['method']==method:r['selected']=int(r['epoch']==best)
 return rows_
if __name__=='__main__':
 plan=read('plan.json');allrows=review()
 synth=rows('data/challenge.jsonl')
 kk=set(x['key']for x in allrows+synth)
 dev=[r for r in allrows if r['y']!=None and r['split']=='validation']
 paths={'exact':{0:dict.fromkeys(kk,0.)},'nli':{0:read('runs/deberta/nli.json')},'pretrained':{0:read('runs/kev/e0.json')}}
 for name in ('kev','nocontext','deberta'):
  log=read('runs/'+name+'/log.json')
  for path,digest in log['input_hashes'].items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest,path
  paths[name]={i:read(f'runs/{name}/e{i}.json') for i in plan['epochs']}
 for opts in paths.values():
  for p in opts.values():assert set(p)==kk and all(0<=s<=1 for s in p.values())
 caps=[plan['fpr_cap']]+plan['sensitivity']
 grid=[r for cap in caps for r in tune(dev,paths,cap)]
 save('validation.csv',grid)
 selected={z['method']:z for z in grid if z['selected'] and z['cap']==caps[0]}
 write('locked.json',selected)
 selected=read('locked.json')
 testall=[r for r in allrows if r['split']=='test']
 test=[r for r in testall if r['y']!=None]
 reasons=Path('data/test_reasons.csv')
 if reasons.exists():
  rm={int(z['no']):z for z in csv.DictReader(reasons.open(encoding='utf-8-sig'))}
  assert set(rm)==set(r['no'] for r in test)
  for r in allrows:
   m=rm.get(r['no'],{});r['kind']=m.get('kind','');r['reason']=m.get('reason','')
 groups={'test':test,'test_real':[r for r in test if r['source']=='real'],'test_generated':[r for r in test if r['source']=='generated'],'test_excl_franklin':[r for r in test if r['group']!='benjamin_franklin'],'challenge':synth}
 for kind in sorted({x.get('kind') for x in test if x.get('kind')}):groups[kind]=[r for r in test if r['kind']==kind]
 for kind in ['day_swap','place_swap']:groups[kind]=[r for r in synth if r['kind']==kind]
 summary=[];replay={};audit=[];bootrows=[]
 chosen={m:(paths[m][v['epoch']],v['threshold']) for m,v in selected.items()}
 for m,(p,t) in chosen.items():
  for group,ds in groups.items():
   paired=defaultdict(list)
   if group in ['challenge','day_swap','place_swap']:
    for x in ds:paired[x['event']].append(int(p[x['key']]>=t)==x['y'])
    assert all(len(q)==2 for q in paired.values())
   n=sum(all(z) for z in paired.values())
   summary.append(dict(method=m,group=group,**metrics(ds,p,t),pairs=len(paired),both_correct=n,paired_accuracy=ratio(n,len(paired))))
  for x in allrows+synth:x[m+'_p']=p[x['key']];x[m+'_accept']=int(p[x['key']]>=t)
  if m!='exact':
   positive=[r for r in testall if p[r['key']]>=t]
   replay[m]=[r['key'] for r in positive]
   replay[m+'_confirmed']=[r['key'] for r in positive if r['vote']=='Y']
   audit.append(dict(method=m,total=len(positive),**{k:sum(r['vote']==k for r in positive) for k in 'YNXDU'}))
   for other in ('nli','pretrained','nocontext'):
    if m!=other:bootrows+=boot(test,(p,t),chosen[other],m,other)
 replay['reference_Y']=[r['key'] for r in test if r['y']==1]
 write('decisions.json',replay)
 save('metrics.csv',summary);save('bootstrap.csv',bootrows);save('audit.csv',audit)
 save('per_candidate.csv',allrows);save('challenge_scores.csv',synth)
 save('sensitivity.csv',[dict(method=r['method'],cap=r['cap'],epoch=r['epoch'],threshold=r['threshold'],**metrics(test,paths[r['method']][r['epoch']],r['threshold'])) for r in grid if r['selected']])
 for row in summary:
  if row['group'] in ('test','challenge'):print(row['method'],row['group'],'FN/FP',row['fn'],row['fp'],'F1',round(row['f1'],3),'pair',row['both_correct'])
 print('extra credit by vote',audit)
