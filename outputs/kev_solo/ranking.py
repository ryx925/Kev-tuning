"""Diagnostic ROC statistics. No threshold from these curves goes into the scorer."""
from solo_common import *
import numpy as np
def profile(rows,method,wt,group):
 # Complete tie blocks only. Returns achievable diagnostic recall given an allowance, not a deployed cutoff.
 vals=np.array([float(r[method+'_score'])for r in rows]);u,arr=np.unique(-vals,return_inverse=True)
 hits=np.zeros((len(group),2,len(u)),dtype=np.float64)
 for r,j in zip(rows,arr):hits[group[r['group']],int(r['vote']=='Y'),j]+=1
 outs=[];q=None
 for s in range(0,len(wt),320):
  block=wt[s:s+320]
  pos=(block@hits[:,1,:]).cumsum(axis=1)
  neg=(block@hits[:,0,:]).cumsum(axis=1)
  if s==0:q=([0]+list(neg[0].astype(int)),[0]+list(pos[0].astype(int)))
  fp=neg/neg[:,[-1]]
  recall=pos/pos[:,[-1]]
  z={}
  for c in [.05,.1]:
   ok=fp<=c+1e-12
   z[f'recall{int(100*c)}']=np.max(np.where(ok,recall,0),axis=1)
  capped=np.minimum(fp,.1)
  # Trapezoidal pAUC with linear interpolation at 0.10 follows the standard ROC curve.
  leftx=np.pad(fp[:,:-1],((0,0),(1,0)));lefty=np.pad(recall[:,:-1],((0,0),(1,0)))
  dx=np.maximum(0,capped-leftx)
  z['mean_recall_0_10']=np.sum(dx*(lefty+.5*(recall-lefty)*dx/np.maximum(1e-15,fp-leftx)),axis=1)/.1
  outs.append(z)
 return {k:np.concatenate([a[k]for a in outs])for k in outs[0]},q
def main():
 detail=csvrows('head/all_scores.csv');rows=[x for x in detail if x['split']!='test' and x['vote']in ['Y','N']]
 group={g:i for i,g in enumerate(sorted({x['group'] for x in rows}))};n=len(group)
 assert n==286
 wt=np.vstack([np.ones(n),np.random.default_rng(122827).multinomial(n,[1/n]*n,size=10000)])
 stats=[];curves=[]
 names=['nli','v2']+list(read('design.json')['runs'])+['head']
 for budget in ['main','tight']:
  d={}
  for name in names:
   m=name if budget=='main'else name+'_tight'
   d[name],(neg,pos)=profile(rows,m,wt,group)
   assert neg[-1]==220 and pos[-1]==342
   curves.extend([dict(budget=budget,method=name,fp=a,tp=b,fpr=a/220,tpr=b/342)for a,b in zip(neg,pos)])
  for name in names:
   for key,values in d[name].items():
    for baseline in ['nli','v2']:
     diff=100*(values-d[baseline][key]);lo,hi=np.percentile(diff[1:],[2.5,97.5])
     stats.append(dict(budget=budget,method=name,stat=key,value=values[0],baseline=baseline,delta_pp=diff[0],lo=lo,hi=hi))
     if baseline=='nli':print(budget,name,key,round(values[0]*100,2),round(diff[0],2),round(lo,2),round(hi,2))
 csvout('ranking.csv',stats);csvout('roc.csv',curves)
if __name__=='__main__':main()
