from pathlib import Path
import csv, hashlib, json
from collections import Counter
import numpy as np
from scipy.stats import rankdata
from scipy.special import expit
import math, re
ROOT=Path(__file__).resolve().parents[2]
K=ROOT/'kev_pilot'
H=ROOT/'semantic_methods_4b_2173ed7_20261223'
def read(p):
 return json.loads(p.read_bytes())
def to_csv(p,rr):
 with Path(p).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,rr[0]);w.writeheader();w.writerows(rr)
def key(r):
 return '/'.join(str(r[k])for k in ['id','pi','gi','i','j'])
def attach(rows):
 keys={r['key'] for r in rows}
 h=hashlib.sha256((H/'pairs.json').read_bytes()).hexdigest()
 old={key(x):(i,x) for i,x in enumerate(read(H/'pairs.json')) if key(x) in keys}
 for r in rows:
  i,q=old[r['key']]
  assert all(q[z]==r[z] for z in ('g','p','split','id'))
 for name in ['base','framed','small','distil','qwen','context']:
  obj=read(H/(name+'.json'))
  assert obj['sha']==h
  for r in rows:
   a,b=obj['scores'][old[r['key']][0]]
   r[name+'_ab']=a;r[name+'_ba']=b
 for method,eps in [('deberta',(1,2)),('kev',(0,1,2)),('nocontext',(1,2))]:
  for ep in eps:
   path=K/'runs'/method/f'e{ep}.json'
   d=read(path)
   for r in rows:r[f'{method}{ep}']=d[r['key']]
def validation():
 vv=[r for r in csv.DictReader((K/'per_candidate.csv').open(encoding='utf-8-sig'))if r['split']=='validation']
 attach(vv)
 for r in vv:r['y']=int(r['y']) if r['y']!='' else None
 return vv
def met(y,x,t):
 h=x>=t
 tp=int(sum(y[h]));fp=int(sum(1-y[h]));pos=int(sum(y));neg=int(len(y)-pos)
 return dict(n=len(y),pos=pos,neg=neg,tp=tp,fp=fp,fn=pos-tp,tn=neg-fp,f1=2*tp/max(1,tp+fp+pos),fpr=fp/max(1,neg),frr=(pos-tp)/max(1,pos))
def choose(y,x,cap=.1):
 order=np.argsort(-x);x=x[order];y=y[order]
 tp=np.r_[0,np.cumsum(y)];fp=np.r_[0,np.cumsum(1-y)]
 okay=np.r_[True,x[1:]<x[:-1],True] & (fp<=(len(y)-tp[-1])*cap)
 best=int(np.argmax(np.where(okay,tp,-1)))
 return x[best-1] if best else np.nextafter(x[0],np.inf)
def report(y,x,g,cap=.1):
 t=choose(y,x,cap)
 c=met(y,x,t)
 unique=sorted(set(g));held=np.zeros(len(y));ts=[]
 for group in unique:
  test=g==group;train=~test
  fold_t=choose(y[train],x[train],cap)
  held[test]=x[test]>=fold_t
  ts.append(fold_t)
 cv=met(y,held,.5)
 auc=(sum(rankdata(x)[y==1])-c['pos']*(c['pos']+1)/2)/c['pos']/c['neg']
 return dict(auc=auc,t=t,tp=c['tp'],fp=c['fp'],f1=c['f1'],tp_oof=cv['tp'],fp_oof=cv['fp'],f1_oof=cv['f1'],t_min=min(ts),t_max=max(ts))
def dev():
 rows=validation();dev=[r for r in rows if r['vote']in ('Y','N')]
 y=np.array([r['y'] for r in dev],int)
 g=np.array([r['group']for r in dev]);assert len(y)==135 and sum(y)==100
 return dev,y,g
if __name__=='__main__':
 d,y,g=dev();print(Counter(g))
 for k in ['nli_p','base_ab','base_ba','framed_ab','framed_ba','small_ab','small_ba','distil_ab','distil_ba','qwen_ab','qwen_ba','context_ab','context_ba','deberta1','deberta2','kev0','kev1','kev2','nocontext1','nocontext2']:
  x=np.array([float(r[k])for r in d])
  z=report(y,x,g)
  print(f"{k:16} {z['auc']:.3f} {z['t']:.8g} {z['tp']}/{z['fp']} {z['tp_oof']}/{z['fp_oof']}  {z['t_min']:.6g}-{z['t_max']:.6g}")
 print('\nNegatives')
 for r in d:
  if r['y']==0:print(r['no'],r['group'],f"{r['kev1']:.3f}/{r['kev2']:.7f} {r['context_ab']:.2f}/{r['context_ba']:.2f}",r['g'],'=>',r['p'])
