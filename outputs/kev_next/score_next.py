"""Offline comparisons on fixed output names. Only frozen Kev logits and a separate NLI benchmark."""
from select_dev import *
import numpy as np
def tests():
 historical=[r for r in csvrows(pilot/'per_candidate.csv') if r['split']=='test']
 sets={'test':historical,'external':jl(v2/'external.jsonl'),'public':jl(v2/'public_pairs.jsonl')}
 for sp,prefix in [('external','vote_'),('public','public_')]:
  pairs=sets[sp]
  for arm in ('a','b'):
   vv={int(x['no']):x for x in csvrows(v2/f'{prefix}{arm}.csv')}
   assert len(vv)==len(pairs)
   for x in pairs:
    row=vv[x['no']];x[arm]=row['vote'];x['reason_'+arm]=row.get('reason','')
  for x in pairs:x['vote']=x['a']if x['a']==x['b']else 'D'
 sets['all_cross']=sets['external']+sets['public']
 assert Counter(x['vote']for x in sets['all_cross'])==Counter(Y=342,N=220,X=223,U=3,D=53)
 assert len({x['key']for x in sets['all_cross']+historical})==1054
 return sets
def forward(name,epoch):
 if name=='nli':
  s=read(pilot/'runs/deberta/nli.json')
  for f in ['ext_nli','pub_nli']:s.update({k:x[0]for k,x in read(v2/(f+'.json')).items()})
 elif name=='old':
  s=read(v2/f'run/e{epoch}.json');s.update(read(v2/f'pub_e{epoch}.json'))
 elif name in ('loss','E0','E1'):
  d=Path('E1') if name=='E1' else previous/('hard' if name=='E0' else 'loss')
  s=read(d/f'full{epoch}.json');chk=read(d/f'reload{epoch}.json')
  assert len(s)==chk['n']==1265 and chk['dev_max_drift']<1e-5 and chk['sha']==sha('test_inputs.jsonl')
  assert chk['adapter']==sha(d/f'epoch{epoch}/adapter_model.safetensors') and chk['head']==sha(d/f'epoch{epoch}/head.pt')
 else:
  s=read(Path('runs',name,f'full{epoch}.json'))
  assert len(s)==1265
 return s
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
  for baseline in ['nli','E0','C','E1']:
   if name==baseline:continue
   other,baseval=estimates[baseline]
   for key in bt:
    diff=(bt[key]-other[key])*100;lo,hi=np.nanquantile(diff,[.025,.975]) if np.isfinite(diff).any() else (None,None)
    res.append(dict(split=split,method=name,baseline=baseline,metric=key,groups=n,yn=len(rows),rounds=rounds,finite=int(np.isfinite(diff).sum()),delta_pp=float(truth_[key][0]-baseval[key][0])*100 if np.isfinite(truth_[key][0]-baseval[key][0]) else None,lo_pp=lo,hi_pp=hi))
 return res

def auc(ds,grp,w,method):
 scores=np.array([float(r[method+'_score']) for r in ds])
 values,order=np.unique(scores,return_inverse=True)
 events=np.zeros((len(grp),2,len(values)),dtype=np.float64)
 for idx,r in enumerate(ds):events[grp[r['group']],int(r['vote']=='Y'),order[idx]]+=1
 out=[]
 for i in range(0,len(w),384):
  sub=w[i:i+384]
  good=sub@events[:,1,:];bad=sub@events[:,0,:]
  prod=good*(np.cumsum(bad,axis=1)-bad*.5)
  with np.errstate(invalid='ignore',divide='ignore'):out.extend(prod.sum(axis=1)/(good.sum(axis=1)*bad.sum(axis=1)))
 return np.array(out)

def discrimination(part,ds0,values):
 eligible=[r for r in ds0 if r['vote'] in ('Y','N')]
 grp={key:i for i,key in enumerate(sorted(set(r['group']for r in eligible)))};n=len(grp)
 w=np.vstack([np.ones(n),np.random.default_rng(122827).multinomial(n,[1/n]*n,size=10000)])
 mapped=[dict(group=x['group'],vote=x['vote'],**{m+'_score':s[x['key']]for m,s in values.items()})for x in eligible]
 ar={m:auc(mapped,grp,w,m)for m in values};ans={}
 for m,v in ar.items():
  ans[m]={'auc':v[0]}
  for k in ['nli','E0']:
   d=100*(v-ar[k]);lo,hi=np.nanquantile(d[1:],[.025,.975])
   ans[m].update({k+'_auc_delta_pp':d[0],k+'_auc_lo':lo,k+'_auc_hi':hi})
 return ans
def main():
 for f in ['initial_hashes.json','locked_hashes.json','scores_hashes.json']:
  for p,h in read(f).items():assert sha(p.replace(chr(92),"/"))==h,p
 sets=tests();fixed=read('locked.json');out=[];splits=[];ci=[];detail={};decisions={}
 memo={}
 for budget,w in fixed.items():
  print('budget',budget,w['choice'])
  rec=w['records'];raw={m:forward(m,e['step'])for m,e in rec.items()}
  for part,rows in sets.items():
   kk=(part,tuple((n,r['step'])for n,r in rec.items()))
   if kk not in memo:memo[kk]=discrimination(part,rows,raw)
   dscores=memo[kk]
   preds={m:{x['key']for x in rows if raw[m][x['key']]>=e['threshold']}for m,e in rec.items()}
   cis=compare(part,rows,preds)
   ci.extend([dict(budget=budget,**r) for r in cis])
   for m,entry in rec.items():
    s=raw[m];t=entry['threshold']
    fixed_row=dict(budget=budget,method=m,chosen=int(m==w['choice']),step=entry['step'],threshold=t,split=part)
    point=metrics(rows,s,t)
    nli=metrics(rows,raw['nli'],rec['nli']['threshold'])
    old=metrics(rows,raw['E0'],rec['E0']['threshold'])
    item=dict(**fixed_row,**point,**dscores[m],delta_vs_nli_pp=(point['f1']-nli['f1'])*100,delta_vs_E0_pp=(point['f1']-old['f1'])*100)
    item['goal']=int(point['f1']>=162/434+.10 and point['fpr']<=.10)
    out.append(item)
    if part=='all_cross':print(m,entry['step'],round(t,6),'TP/FP/X',point['tp'],point['fp'],point['wrong'],'f1/fpr/auc',*[round(v*100,2)for v in [point['f1'],point['fpr'],dscores[m]['auc']]])
    for dim in ('book','source'):
     for g in sorted(set(r[dim]for r in rows)):
      group=[r for r in rows if r[dim]==g]
      splits.append(dict(**fixed_row,dimension=dim,group=g,**metrics(group,s,t)))
    if part=='test':
     decisions[m+'_'+budget]=sorted(preds[m])
     decisions[m+'_'+budget+'_confirmed']=sorted(r['key']for r in rows if r['vote']=='Y' and r['key'] in preds[m])
   if part=='all_cross':continue
   for x in rows:
    key=x['key'];z=detail.setdefault(key,{k:x[k]for k in 'key no split id actor g p book source group vote a b'.split()})
    z.update(reason_a=x.get('reason_a',x.get('reason','')),reason_b=x.get('reason_b',''))
    for m,entry in rec.items():
     name=m if budget=='main' else m+'_'+budget
     z[name+'_score']=raw[m][key];z[name+'_threshold']=entry['threshold'];z[name+'_accept']=int(key in preds[m])
 assert len(detail)==1054
 csvout('metrics.csv',out);csvout('groups.csv',splits);csvout('paired.csv',ci);csvout('details.csv',list(detail.values()));dump('decisions.json',decisions)
 assert next(r for r in out if r['budget']=='main' and r['method']=='nli'and r['split']=='all_cross')['tp']==81
 assert next(r for r in out if r['budget']=='main' and r['method']=='old'and r['split']=='all_cross')['fp']==60
 dump('metrics_hashes.json',{p:sha(p)for p in ['locked.json','metrics.csv','groups.csv','paired.csv','details.csv','decisions.json','score_next.py']})
if __name__=='__main__':main()
