"""Paired AUROC with tied scores receiving half a hit. No operating thresholds fitted."""
from prepare_round import *
import numpy as np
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
if __name__=='__main__':
 allrows=[r for r in csvrows('details.csv')if r['vote'] in ['Y','N']]
 results=[]
 for name in ['external','public','all_cross','test']:
  ds=[r for r in allrows if (r['split']!='test' if name=='all_cross' else r['split']==name)]
  grp={x:i for i,x in enumerate(sorted(set(r['group']for r in ds)))};n=len(grp)
  draws=np.random.default_rng(122827).multinomial(n,[1/n]*n,size=10000)
  draws=np.vstack([np.ones(n),draws])
  vals={m:auc(ds,grp,draws,m) for m in ['nli','nli_both','kev1','kev_v2','qwen_pair','fusion','v2_pair','blend']}
  for m,v in vals.items():
   l,h=np.nanquantile(v[1:],[.025,.975])
   row=dict(split=name,method=m,auc=v[0],low=l,high=h)
   for b in ['nli','nli_both']:
    delta=100*(v-vals[b]);lo,hi=np.nanquantile(delta[1:],[.025,.975])
    row.update({b+'_delta':delta[0],b+'_lo':lo,b+'_hi':hi})
   results.append(row)
   if name=='all_cross':print(m,round(v[0],4),*[round(row['nli_'+q],2)for q in ['delta','lo','hi']])
 lookup={(r['split'],r['method']):r for r in csvrows('metrics.csv')}
 for r in results:assert abs(r['auc']-float(lookup[r['split'],r['method']]['auc']))<1e-10
 csvout('auc_comparison.csv',results)
