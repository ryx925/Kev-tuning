"""Development only. Source-level held-out threshold diagnostics; strategy exploration used the development set."""
from pathlib import Path
import hashlib,csv,json,os
import numpy as np
from metrics import K,H,read,to_csv,choose,met,key
from strategy import raw_scores,score_one,qwen_message,locked
from collections import Counter
HERE=Path(__file__).resolve().parent;os.chdir(HERE)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def raw_cache(rows):
 # No labels or source identifiers are used as model features.
 old={key(p):(i,p)for i,p in enumerate(read(H/'pairs.json')) if p['split']=='validation'}
 q=read(H/'qwen.json')
 assert q['sha']==sha(H/'pairs.json')
 k=read(K/'runs/kev/e1.json')
 n=read(K/'runs/deberta/nli.json')
 out=[]
 for r in rows:
  idx,s=old[r['key']]
  assert r['split']==s['split']=='validation'
  assert all(r[f]==s[f] for f in ('p','g','id'))
  a,b=q['scores'][idx]
  out.append(dict(key=r['key'],kev1=k[r['key']],qwen_ab=a,qwen_ba=b,nli=n[r['key']]))
 return out
def score_dev():
 rows=[r for r in csv.DictReader((K/'per_candidate.csv').open(encoding='utf-8-sig'))if r['split']=='validation']
 forward=raw_cache(rows)
 scores=[raw_scores(**{k:v for k,v in r.items()if k!='key'})for r in forward]
 yesno=np.array([r['vote'] in ('Y','N')for r in rows])
 dev=[r for r,h in zip(rows,yesno) if h]
 y=np.asarray([int(r['y']) for r in dev]);g=np.asarray([r['group']for r in dev])
 assert len(dev)==135 and sum(y)==100 and len(set(g))==20
 models=['nli','kev1','qwen_pair','fusion']
 threshold={};results=[];folds=[];sensitivity=[]
 outs=[{k:r[k] for k in ('key','no','group','source','vote','y')}for r in dev]
 for method in models:
  raw=np.asarray([z[method]for z in scores]);s=raw[yesno]
  t=choose(y,s);threshold[method]=float(t)
  count=Counter(r['vote']for r,p in zip(rows,raw)if p>=t)
  results.append(dict(method=method,stage='validation',threshold=t,**met(y,s,t),X=count['X'],D=count['D'],U=count['U']))
  held=np.zeros(len(y));ts=np.zeros(len(y))
  assert len(set(g))==20
  for group in sorted(set(g)):
   test=g==group;train=~test
   t_local=choose(y[train],s[train]);ts[test]=t_local
   held[test]=(s[test]>=t_local).astype(int)
   fold=met(y[test],s[test],t_local)
   if not fold['pos']:fold['frr']=None
   if not fold['neg']:fold['fpr']=None
   folds.append(dict(method=method,held_out=group,threshold=t_local,**fold))
  results.append(dict(method=method,stage='LOSO',threshold='',**met(y,held,.5),X='',D='',U=''))
  for i,d in enumerate(outs):
   d[method+'_score']=s[i];d[method+'_accept']=int(s[i]>=t)
   d[method+'_held_threshold']=ts[i];d[method+'_held_accept']=int(held[i])
  for cap in [0.,.05,.10,.15,.20]:
   tt=choose(y,s,cap)
   sensitivity.append(dict(method=method,cap=cap,threshold=tt,**met(y,s,tt)))
 frozen=dict(version=1,decision='score >= threshold',clip=1e-7,formula='logit(kev1)+(logit(qwen_ab)+logit(qwen_ba))/6',thresholds=threshold,threshold_fit='validation Y/N only, maximize TP subject to FPR <= 0.10, then minimize FP, then highest threshold among observed values. Include reject all as fallback.',kev1='kev_pilot/runs/kev/epoch1',qwen_meta=read(H/'qwen.json')['meta'],qwen_source='outputs/semantic_methods_4b_2173ed7_20261223/qwen.py',source_sha256={str(path.relative_to(HERE.parents[2])):sha(path) for path in [H/'qwen.py',H/'qwen.json',H/'pairs.json',K/'runs/kev/e1.json',K/'runs/deberta/nli.json',HERE/'strategy.py']})
 dump('frozen.json',frozen);locked.cache_clear()
 fw=[f for f,h in zip(forward,yesno) if h]
 for d,f in zip(outs,fw):
  calc=score_one(**{k:v for k,v in f.items() if k!='key'})
  assert all(d[k]==v for k,v in calc.items())
 Path('validation_forward.jsonl').write_text(''.join(json.dumps(f)+'\n'for f in fw),encoding='utf8')
 to_csv('validation_scores.csv',outs);to_csv('validation_summary.csv',results)
 to_csv('held_by_group.csv',folds);to_csv('threshold_sensitivity.csv',sensitivity)
 print('strategy frozen, development only')
 for row in results:print(row)
if __name__=='__main__':score_dev()
