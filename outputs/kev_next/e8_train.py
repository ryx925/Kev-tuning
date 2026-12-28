"""Exploratory loss and validation calibration after E1-E7. No evaluation votes."""
from exact import *
from train_grid import build_labels
root=Path('E8')
def choosecut(s):
 q={}
 for vote,idx in [('N',3),('X',5)]:
  vals=sorted([s[r['key']] for r in validation() if r['vote']==vote],reverse=True)
  hi,lo=vals[idx-1],vals[idx]
  q[vote]=dict(hi=hi,lo=lo,t=(lo+hi)/2 if lo<hi else math.nextafter(hi,math.inf))
 t=max(u['t']for u in q.values());a=metrics(validation(),s,t)
 assert a['fp']<=3 and a['wrong']<=5
 return dict(threshold=t,boundary=q,**a)
def pauc(s):
 counts=defaultdict(Counter)
 for r in validation():counts[s[r['key']]][r['vote']]+=1
 area=pos=neg=0.
 for v,c in sorted(counts.items(),reverse=True):
  dx=c['N']/35;dy=c['Y']/100
  if dx>0:
   w=min(.1-neg,dx);area+=w*(pos+.5*dy*w/dx)
  pos+=dy;neg+=dx
  if neg>=.1:break
 return area/.1
def main():
 for p,h in read('cache_meta.json')['sha256'].items():assert sha(p)==h
 pool=build_labels();cache=torch.load('inputs_cache.pt',weights_only=True,map_location='cpu')
 x=torch.cat([cache['train'],cache['real']]).cuda()[list(range(1492))+pool[0]+pool[1]]
 y=torch.tensor([0,1]*746+[0]*len(pool[0])+[1]*len(pool[1]),device='cuda')
 e=Engine();init=e.state();dv=Exact(e,'dev',cache)
 keys=[r['key']for r in jl('dev.jsonl')]
 m=read('locked.json')['main'];chosen=m['choice'];step=m['records'][chosen]['step']
 records={}
 def add(n,b,s):
  records[n]=dict(step=b,area=pauc(s),midpoint=choosecut(s),ordinary=fit(s,n,b,.10))
 for n,s in [('nli',read(pilot/'runs/deberta/nli.json')),('E0',read(previous/'hard/e1.json')),(chosen,read(f'runs/{chosen}/dev{step}.json'))]:
  add(n,m['records'][n]['step'],s)
 names=['E8','E8_repeat'];allruns={}
 for name,seed in zip(names,[1229,1230]):
  e.restore(init);torch.manual_seed(seed)
  opt=torch.optim.AdamW(list(e.params.values()),lr=1.2e-5,weight_decay=.01)
  where=Path('runs')/name;where.mkdir(parents=True,exist_ok=True)
  scores={};history=[]
  for it in range(1,81):
   if (it-1)%16==0:guard()
   e.train();opt.zero_grad(set_to_none=True)
   z,_=e.forward(x);s=z[:,1]-z[:,0];n,p=s[:1492:2],s[1:1492:2];j=1492+len(pool[0]);rn=s[1492:j]
   vals=F.cross_entropy(z,y,label_smoothing=.08,reduction='none')
   ce=.50*vals[:1492].mean()+.25*(vals[1492:j].mean()+vals[j:].mean())
   def tail(x):return F.softplus(.50+x.topk(math.ceil(.10*len(x))).values).mean()
   loss=ce+.15*F.softplus(1.+n-p).mean()+.175*(tail(n)+tail(rn))
   loss.backward();torch.nn.utils.clip_grad_norm_(list(e.params.values()),1.,error_if_nonfinite=True)
   opt.step();history.append(loss.item())
   if it in [8,24,48,80]:
    dev=dict(zip(keys,dv.score().tolist()))
    dump(where/f'dev{it}.json',dev);torch.save(e.state(),where/f's{it}.pt');scores[it]=pauc(dev)
  dump(where/'train.json',dict(seed=seed,loss=history,pauc=scores))
  b=max(scores,key=scores.get)if name=='E8'else records['E8']['step']
  add(name,b,read(where/f'dev{b}.json'))
  print(name,b,scores,records[name]['midpoint']['threshold'])
 dump(root/'locked.json',records)
 frozen=[root/'locked.json',root/'plan.txt','e8_train.py','locked.json',data/'consensus.csv']
 dump(root/'lock_hashes.json',{str(p):sha(p)for p in frozen})
 e.restore(init);tst=Exact(e,'test',cache)
 keys+=[x['key']for x in jl('test_inputs.jsonl')]
 for n in names:
  b=records[n]['step'];where=Path('runs',n)
  e.restore(torch.load(where/f's{b}.pt',weights_only=True))
  raw=dict(zip(keys,torch.cat([dv.score(),tst.score()]).tolist()))
  assert all(raw[k]==v for k,v in read(where/f'dev{b}.json').items())
  dump(where/f'full{b}.json',raw)
  if n=='E8':e.save(where/f'epoch{b}')
  allruns[str(where/f'full{b}.json')]=sha(where/f'full{b}.json')
 for file in (Path('runs/E8')/f"epoch{records['E8']['step']}").glob('adapter*'):allruns[str(file)]=sha(file)
 p=Path('runs/E8')/f"epoch{records['E8']['step']}/head.pt";allruns[str(p)]=sha(p)
 dump(root/'scores_hashes.json',allruns)
if __name__=='__main__':main()
