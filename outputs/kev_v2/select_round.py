"""Lock all operating points using the historical validation split only."""
from prepare_round import *
from research.strategy import logp,locked
import math
d=Path('../semantic_methods_4b_2173ed7_20261223')
def old_forward(split):
 pairs=read(d/'pairs.json')
 scores=read(d/'qwen.json');base=read(d/'base.json')
 assert scores['sha']==base['sha']==sha(d/'pairs.json')
 lookup={'/'.join(str(r[a]) for a in ['id','pi','gi','i','j']):i for i,r in enumerate(pairs) if r['split']==split}
 kv1=read(pilot/'runs/kev/e1.json');kv2=read(pilot/'runs/kev/e2.json');na=read(pilot/'runs/deberta/nli.json')
 out={}
 for r in jl(pilot/'data/real.jsonl'):
  if r['split']!=split:continue
  key=r['key'];idx=lookup[key];q=pairs[idx]
  assert q['g']==r['g'] and q['p']==r['p']
  out[key]=(kv1[key],scores['scores'][idx],na[key],base['scores'][idx][1],kv2[key])
 return out
def ext_forward():
 a=read('ext_kev.json');b=read('ext_qwen.json');c=read('ext_nli.json')
 return {k:(a[k],b[k],c[k][0],c[k][1],None) for k in a}
def stack(forward,new):
 ret=defaultdict(dict)
 for k,(kv,qq,n,rev,kv2) in forward.items():
  a,b=qq;logq=(logp(a)+logp(b))/2;v=logp(kv);w=new[k]
  vals=dict(nli=n,nli_both=min(n,rev),kev1=kv,qwen_pair=logq,fusion=v+logq/3,kev_v2=w,
            v2_pair=w+logq/3,blend=(w+v/3+logq)/3,guard=float(min(a,b)>=.5 and kv>=locked()['thresholds']['kev1']))
  if kv2!=None:vals['pilot']=kv2
  for tag,score in vals.items():ret[tag][k]=score
 return ret
def ratio(a,b):return a/b if b else None
def metrics(ds,s,t):
 c=Counter((x['vote'],int(s[x['key']]>=t))for x in ds)
 tp,fn,fp,tn=c['Y',1],c['Y',0],c['N',1],c['N',0]
 return dict(n=len(ds),yn=tp+fn+fp+tn,pos=tp+fn,neg=tn+fp,tp=tp,fn=fn,fp=fp,tn=tn,frr=ratio(fn,tp+fn),fpr=ratio(fp,fp+tn),precision=ratio(tp,tp+fp),f1=ratio(2*tp,2*tp+fn+fp),wrong_pair_accept=c['X',1],wrong_pair_n=c['X',0]+c['X',1],uncertain_accept=c['D',1]+c['U',1],accepted=sum(v for (k,i),v in c.items() if i))
def choose(ds,s,cap):
 ts=sorted(set(s[x['key']] for x in ds if x['vote'] in ['Y','N']))
 ts.append(max(s.values())+1.)
 fit=[]
 for t in ts:
  a=metrics(ds,s,t)
  if a['fpr']<=cap:fit.append((a['fn'],a['fp'],-t))
 return -min(fit)[2]
def main():
 dev=[r for r in csvrows(pilot/'per_candidate.csv') if r['split']=='validation']
 assert len(dev)==211 and sum(r['vote'] in ['Y','N'] for r in dev)==135
 work=old_forward('validation');trials=[];selected={};opts=read('plan.json')
 raw={e:stack(work,read(f'run/e{e}.json'))for e in [1,2]}
 fixed={**locked()['thresholds'],'guard':1.,'pilot':read(pilot/'locked.json')['kev']['threshold']}
 for name in raw[1]:
  for cap in [.1,.05]:
   if cap==.05 and name in ['guard','pilot']:continue
   scored=[]
   for epoch in ([1,2]if name in ['kev_v2','v2_pair','blend']else [1]):
    s=raw[epoch][name]
    t=fixed[name] if name in fixed and cap==.1 else choose(dev,s,cap)
    res=metrics(dev,s,t);assert res['fpr']<=cap
    alias=name if cap==.1 else name+'_strict'
    item=dict(method=alias,formula=name,epoch=epoch if name in ['kev_v2','v2_pair','blend'] else (1 if name in ['fusion','kev1','guard'] else (2 if name=='pilot' else 0)),threshold=t,cap=cap,**res)
    scored.append(item);trials.append(item)
   selected[alias]=min(scored,key=lambda z:(z['fn'],z['fp'],z['epoch'],-z['threshold']))
 assert selected['nli']['tp']==40 and selected['fusion']['tp']==70 and selected['fusion']['fp']==1
 for r in trials:r['selected']=int(selected[r['method']]['epoch']==r['epoch'])
 csvout('validation.csv',trials)
 dump('frozen_v2.json',selected)
 dump('freeze_audit.json',{str(p):sha(p)for p in ('frozen_v2.json','select_round.py','plan.json','run/e1.json','run/e2.json','research/frozen.json','research/strategy.py','v2_train.jsonl')})
 for name,r in selected.items():print(name,r['epoch'],'at',r['threshold'],'TP',r['tp'],'FP',r['fp'],'F1',r['f1'])
if __name__=='__main__':main()
