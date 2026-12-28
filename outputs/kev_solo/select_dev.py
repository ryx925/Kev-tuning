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
def scoredev(tag,ep):
 if tag=='v2':return read(v2/f'run/e{ep}.json')
 if tag=='nli':return read(pilot/'runs/deberta/nli.json')
 return read(f'{tag}/e{ep}.json')
def order(r):
 return r['fn'],r['fp'],r['wrong'],r['epoch'],['nli','v2','loss','hard','layers'].index(r['method']),-r['threshold']
def cutoff(dev,tag,ep,cap):
 s=scoredev(tag,ep)
 ts={s[r['key']]for r in dev if r['vote'] in ['Y','N','X']}
 assert all(math.isfinite(t)for t in ts)
 best=None
 for t in sorted(ts|{max(ts)+1}):
  m=metrics(dev,s,t)
  if m['fpr']>cap or m['wrong_rate']>cap:continue
  r=dict(method=tag,epoch=ep,cap=cap,threshold=t,**m)
  if best is None or order(r)<order(best):best=r
 assert best is not None
 return best
def run(partial=False):
 dev=validation();tags=['nli','v2']+list(read('design.json')['runs']);items=[];winners={}
 if partial:tags=[x for x in tags if x in ['nli','v2'] or Path(x,'e2.json').is_file()]
 for cap,budget in [(.1,'main'),(.05,'tight')]:
  choices={}
  for tag in tags:
   trials=[cutoff(dev,tag,ep,cap)for ep in ([0]if tag=='nli'else [1,2])]
   best=min(trials,key=order);choices[tag]=dict(best)
   for t in trials:t['chosen_epoch']=int(t is best)
   items+=trials
   if tag=='nli' and cap==.1:assert best['tp']==40
   print(budget,tag,'epoch',best['epoch'],'t',best['threshold'],'tp/fp/x',best['tp'],best['fp'],best['wrong'],'f1',round(best['f1'],4))
  if 'loss' in choices:
   use=min((r for n,r in choices.items()if n not in ['nli','v2']),key=order)
   winners[budget]=dict(choice=use['method'],records=choices)
 if not partial:
  assert winners['main']['records']['nli']['threshold']==0.8625534176826477
  assert winners['main']['records']['v2']['threshold']==1.4375
  csvout('dev_search.csv',items);dump('locked.json',winners)
  check=['design.json','solo_loss.py','solo_opt.py','layerwise.py','solo_train.py','select_dev.py','dev.jsonl','locked.json','expanded.jsonl','initial_hashes.json','audit.json']+[f'{s}/e{i}.json' for s in tags[2:] for i in [1,2]]
  for w in winners.values():
   for name,r in w['records'].items():
    if name in tags[2:]:
     check += [f"{name}/epoch{r['epoch']}/{kind}" for kind in ('adapter_model.safetensors','head.pt','adapter_config.json')]
  check+=['layers/optimizer_groups.json']
  dump('locked_hashes.json',{p:sha(p) for p in check})
  print('Selected',[(k,x['choice'])for k,x in winners.items()])
if __name__=='__main__':run('--partial'in sys.argv)

