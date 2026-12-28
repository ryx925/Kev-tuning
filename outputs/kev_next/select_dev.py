"""Selection uses only validation keys and their original AI votes."""
from solo_common import *
import math
def ratio(a,b):return a/b if b else None
def metrics(ds,s,t):
 c=Counter((x['vote'],int(s[x['key']]>=t)) for x in ds)
 tp,fn,fp,tn=c['Y',1],c['Y',0],c['N',1],c['N',0]
 x,xn=c['X',1],c['X',1]+c['X',0]
 return dict(n=len(ds),yn=tp+fn+fp+tn,pos=tp+fn,neg=fp+tn,tp=tp,fp=fp,fn=fn,tn=tn,f1=ratio(2*tp,2*tp+fn+fp),fpr=ratio(fp,fp+tn),frr=ratio(fn,tp+fn),precision=ratio(tp,tp+fp),recall=ratio(tp,tp+fn),wrong=x,wrong_n=xn,wrong_rate=ratio(x,xn),uncertain=c['U',1]+c['D',1],accepted=sum(n for (vote,x),n in c.items()if x))
def validation():
 keys={x['key'] for x in jl('dev.jsonl')}
 rows=[{k:r[k]for k in ['key','vote','group']}for r in csvrows(pilot/'per_candidate.csv')if r['split']=='validation']
 assert len(rows)==211 and set(r['key']for r in rows)==keys and Counter(x['vote']for x in rows)==Counter(Y=100,N=35,X=54,D=19,U=3)
 return rows

previous=Path('../kev_solo')
plan=read('plan.json')
def sortkey(r):
 return (r['fn'],r['fp'],r['wrong'],r['step'],-r['threshold'])
def fit(scores,name,step,cap):
 dev=validation()
 ts={scores[r['key']]for r in dev if r['vote'] in ['Y','N','X']}
 assert all(math.isfinite(t)for t in ts)
 choices=[]
 for t in sorted(ts|{max(ts)+1}):
  m=metrics(dev,scores,t)
  if m['fpr']<=cap and m['wrong_rate']<=cap:
   choices.append(dict(method=name,step=step,cap=cap,threshold=t,**m))
 return min(choices,key=sortkey)
def existing():
 opt={}
 for name,tags in [('nli',[0]),('old',[1,2]),('E0',[1]),('loss',[1,2]),('E1',[1,2])]:
  if name=='nli':raw={0:read(pilot/'runs/deberta/nli.json')}
  elif name=='old':raw={e:read(v2/f'run/e{e}.json') for e in tags}
  elif name=='E0':raw={1:read(previous/'hard/e1.json')}
  else:raw={e:read((previous if name=='loss' else Path('.'))/name/f'e{e}.json')for e in tags}
  opt[name]=[fit(raw[e],name,e,c) for c in [.10,.05]for e in tags]
 return opt
def best(rs,cap):return min((r for r in rs if r['cap']==cap),key=sortkey)
def write_e1():
 opts=existing()
 frozen={k:{m:best(rs,c)for m,rs in opts.items()}for k,c in [('main',.1),('tight',.05)]}
 assert frozen['main']['E0']['threshold']==1.3125 and frozen['main']['nli']['threshold']==0.8625534176826477
 dump('base_freeze.json',frozen)
 for k,r in frozen.items():print(k,r['E1'])
if __name__=='__main__':write_e1()
