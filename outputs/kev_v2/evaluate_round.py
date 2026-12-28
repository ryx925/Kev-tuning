"""Read frozen choices then pair all predictions to the same held-out votes."""
from select_round import *
import numpy as np
def truth():
 test=[x for x in csvrows(pilot/'per_candidate.csv') if x['split']=='test']
 extra=jl('external.jsonl')
 a,b=[{int(x['no']):x for x in csvrows(f'vote_{k}.csv')}for k in 'ab']
 assert set(a)==set(b)==set(range(1,170))
 for x in extra:
  aa,bb=a[x['no']],b[x['no']]
  x.update(a=aa['vote'],b=bb['vote'],reason_a=aa['reason'],reason_b=bb['reason'])
  x['vote']=x['a'] if x['a']==x['b'] else 'D'
 assert Counter(x['vote'] for x in extra)==Counter(Y=71,N=44,X=43,D=9,U=2)
 assert len(test)==213 and sum(x['vote']=='Y' for x in test)==86 and sum(x['vote']=='N'for x in test)==35
 return {'test':test,'external':extra}
def bscore(mat):
 t,f,u,v=mat.T
 with np.errstate(invalid='ignore',divide='ignore'):
  return dict(f1=2*t/(2*t+f+u),frr=f/(t+f),fpr=u/(u+v),precision=t/(t+u))
def compare(split,ds,preds,rounds=10000):
 rows=[x for x in ds if x['vote'] in ['Y','N']]
 groups=sorted({x['group']for x in rows});n=len(groups)
 wt=np.random.default_rng(122827).multinomial(n,[1/n]*n,size=rounds)
 estimates={};res=[]
 for m,decisions in preds.items():
  z=np.zeros((n,4),dtype='int64')
  for x in rows:z[groups.index(x['group']),2*(x['vote']=='N')+int(x['key'] not in decisions)]+=1
  estimates[m]=bscore(wt@z),bscore(z.sum(axis=0).reshape(1,-1))
 for name,(bt,truth_) in estimates.items():
  for baseline in ['nli','nli_both']:
   if name==baseline:continue
   other,baseval=estimates[baseline]
   for key in bt:
    diff=(bt[key]-other[key])*100;lo,hi=np.nanquantile(diff,[.025,.975]) if np.isfinite(diff).any() else (None,None)
    res.append(dict(split=split,method=name,baseline=baseline,metric=key,groups=n,yn=len(rows),rounds=rounds,finite=int(np.isfinite(diff).sum()),delta_pp=float(truth_[key][0]-baseval[key][0])*100 if np.isfinite(truth_[key][0]-baseval[key][0]) else None,lo_pp=lo,hi_pp=hi))
 return res
def add_public():
 pairs=jl('public_pairs.jsonl');N=len(pairs)
 assert N==read('pub_audit.json')['n']
 for p,h in read('pub_audit.json')['sha'].items():assert sha(p)==h
 for name in ['a','b']:
  v=csvrows(f'public_{name}.csv');tokens={int(x['no']):x['vote'].strip()for x in v}
  assert len(v)==N and set(tokens)==set(range(1,N+1)) and set(tokens.values())<=set('YNUX')
  for x in pairs:x[name]=tokens[x['no']]
 for x in pairs:x['vote']=x['a']if x['a']==x['b']else 'D'
 return pairs
def pub_forward():
 a=read('pub_kev.json');b=read('pub_qwen.json');c=read('pub_nli.json')
 return {k:(a[k],b[k],c[k][0],c[k][1],None) for k in a}
def auc_calc(ds,s):
 vals=[[s[x['key']]for x in ds if x['vote']==y] for y in ('Y','N')]
 arr=np.subtract.outer(*vals)
 return float(np.mean((arr>0)+.5*(arr==0))) if arr.size else None
def main():
 for p,h in read('freeze_audit.json').items():assert sha(p)==h,p
 locked_now=read('frozen_v2.json');summary=[];groups=[];details=[];ci=[];decisions={}
 sets=truth();full='--public' in sys.argv
 if full:sets['public']=add_public()
 def param(name):
  if name=='guard_qwen':return dict(epoch=0,cap=None)
  return locked_now[{'guard_v2':'kev_v2','guard_tight':'kev_v2_strict'}.get(name,name)]
 for split,ds in sets.items():
  f=old_forward(split) if split=='test' else ext_forward() if split=='external' else pub_forward()
  assert set(f)=={x['key']for x in ds}
  raw={e:stack(f,read(f'run/e{e}.json' if split!='public' else f'pub_e{e}.json'))for e in [1,2]}
  best={name:(raw[r['epoch'] or 1][r['formula']],r['threshold'])for name,r in locked_now.items() if r['formula'] in raw[1]}
  v,t=best['kev_v2']
  best['guard_v2']=({k:float(v[k]>=t and min(f[k][1])>=.5)for k in v},1.)
  u,h=best['kev_v2_strict']
  best['guard_tight']=({k:float(u[k]>=h and min(f[k][1])>=.5) for k in u},1.)
  best['guard_qwen']=({k:float(min(f[k][1])>=.5) for k in u},1.)
  preds={m:{x['key']for x in ds if s[x['key']]>=t}for m,(s,t)in best.items()}
  for x in ds:
   row={k:x[k]for k in 'key no split id actor g p book source group vote a b'.split()}
   row.update(reason_a=x.get('reason_a',x.get('reason','')),reason_b=x.get('reason_b',''))
   for name,(s,t) in best.items():
    if name=='pilot' or name.endswith('_strict'):continue
    row[name+'_score']=s[x['key']];row[name+'_threshold']=t;row[name+'_accept']=int(x['key']in preds[name])
   details.append(row)
  for name,(s,t) in best.items():
   val=param(name);r=dict(split=split,method=name,epoch=val['epoch'],cap=val['cap'],threshold=t,auc=auc_calc(ds,s) if not name.startswith("guard") else None,**metrics(ds,s,t))
   summary.append(r)
   if split=='test' and not name.endswith('_strict'):
    decisions[name]=sorted(preds[name])
    decisions[name+'_confirmed']=sorted(x['key']for x in ds if x['vote']=='Y'and x['key'] in preds[name])
   for dim in ('book','source'):
    for group in sorted({x[dim] for x in ds}):
     subset=[x for x in ds if x[dim]==group]
     groups.append(dict(split=split,method=name,dimension=dim,group=group,**metrics(subset,s,t)))
  ci+=compare(split,ds,preds)
  print(split,len(ds),Counter(x['vote'] for x in ds))
 if full:
  kept=[r for r in details if r['split']!='test']
  sets['all_cross']=kept
  preds={}
  for m in best:
   if m.endswith('_strict'):continue
   group_s={x['key']:x[m+'_score']for x in kept};t=best[m][1]
   preds[m]={k for k,v in group_s.items() if v>=t}
   val=param(m)
   summary.append(dict(split='all_cross',method=m,epoch=val['epoch'],cap=val['cap'],threshold=t,auc=auc_calc(kept,group_s) if not m.startswith('guard') else None,**metrics(kept,group_s,t)))
   for group in sorted({x['book'] for x in kept}):
    subset=[x for x in kept if x['book']==group]
    groups.append(dict(split='all_cross',method=m,dimension='book',group=group,**metrics(subset,group_s,t)))
  ci+=compare('all_cross',kept,preds)
 for r in summary:
  b=next(x for x in summary if x['split']==r['split'] and x['method']=='nli')
  r['delta_f1_pp']=100*(r['f1']-b['f1']);r['goal']=int(r['delta_f1_pp']>=10 and r['fpr']<=.1 and r['frr']<b['frr'])
  r['fp_le_nli']=int(r['fp']<=b['fp'])
  print(r['split'],r['method'],r['tp'],r['fp'],r['wrong_pair_accept'],round(100*r['f1'],2),round(100*r['fpr'],2),r['goal'])
 csvout('metrics.csv',summary);csvout('groups.csv',groups);csvout('details.csv',details);csvout('paired.csv',ci);dump('decisions.json',decisions)
 dump('results_manifest.json',{str(p):sha(p)for p in ['vote_a.csv','vote_b.csv','external.jsonl','ext_kev.json','ext_qwen.json','ext_nli.json',pilot/'per_candidate.csv','frozen_v2.json','metrics.csv','groups.csv','details.csv','paired.csv','decisions.json','evaluate_round.py','extension_plan.json']+(['public_a.csv','public_b.csv','public_pairs.jsonl','pub_audit.json']+[f'pub_{m}.json' for m in ['e1','e2','nli','kev','qwen']] if full else [])})
if __name__=='__main__':main()

