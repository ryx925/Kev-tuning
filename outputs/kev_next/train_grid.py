"""Pre-specified short LoRA runs. Do not import any test labels."""
from engine import *
from exact import Exact
def norm(s):return re.sub(r'\W+',' ',s.casefold()).strip()
def key(x):return tuple(norm(x['state'][k])for k in ['reference_activity','candidate_activity'])
def build_labels():
 held={key(x['request'])for tag in ['dev.jsonl','test_inputs.jsonl']for x in jl(tag)}
 train={key(x)for x in jl(source)}
 assert read(data/'extract.json')['remaining']==0
 pairs=jl(data/'pairs.jsonl')
 votes=[]
 for arm in 'ab':
  vv=csvrows(data/f'vote_{arm}.csv')
  byid={int(x['no']):x['vote'].strip()for x in vv}
  assert len(vv)==len(byid)==len(pairs) and set(byid)==set(range(1,len(pairs)+1)) and set(byid.values())<=set('YNXU'),(arm,len(vv),len(pairs))
  votes.append(byid)
 seen=set();allrows=[];pool=[[],[]]
 for i,(pair,r) in enumerate(zip(pairs,realrows())):
  k=key(r);a,b=[v[i+1]for v in votes];v=a if a==b else 'D'
  reason='overlap' if k in held or k in train else 'duplicate' if k in seen else 'ambiguous' if v not in ('Y','N') else 'ok'
  if reason=='ok':pool[int(v=='Y')].append(i);seen.add(k)
  allrows.append(dict(**pair,a=a,b=b,vote=v,status=reason))
 csvout(data/'consensus.csv',allrows)
 meta=dict(n=len(allrows),votes=Counter(x['vote']for x in allrows),status=Counter(x['status'] for x in allrows),counts=[len(u)for u in pool],
           docs=len({x['id'] for x in allrows if x['status']=='ok'}),by_origin={o:Counter(x['vote'] for x in allrows if x['origin']==o and x['status']=='ok')for o in sorted({r['origin']for r in allrows})})
 print('E5',meta);dump(data/'used.json',meta)
 assert min(map(len,pool))>0
 return [[j+1492 for j in u]for u in pool]
def contrast(q,ys):
 q=F.normalize(q,dim=-1);a=q@q.T/.07
 diag=torch.eye(len(q),device=q.device,dtype=torch.bool)
 pos=(ys[:,None]==ys[None,:])&~diag
 logp=a-a.masked_fill(diag,-1e6).logsumexp(-1,keepdim=True)
 return -(logp*pos).sum(1).div(pos.sum(1)).mean()
def symmetric(z,w):
 p=F.log_softmax(z,1);q=F.log_softmax(w,1)
 return .5*((p.exp()-q.exp())*(p-q)).sum(1).mean()
def objective(z,q,y,config,hard):
 s=z[:,1]-z[:,0];n,p=s[::2],s[1::2]
 ce=F.cross_entropy(z,y,label_smoothing=.08)
 loss=ce+.15*F.softplus(1+n-p).mean()
 if hard is not None:
  h=hard[:,1]-hard[:,0]
  loss=loss+.35*F.softplus(1.5+h[:,None]-p[None,:]).mean()
 if config['con']:loss=loss+.10*contrast(q,y)
 return loss
def run(engine,initial,x,dv,pool,cfg,name,seed):
 e=engine;e.restore(initial);rng=random.Random(seed);torch.manual_seed(seed)
 opt=torch.optim.AdamW(list(e.params.values()),lr=plan['lr'],weight_decay=.01)
 where=Path('runs')/name;where.mkdir(parents=True,exist_ok=True)
 out=[];losses=[];start=time.monotonic();seen=set();sampled=Counter()
 y=torch.tensor([0,1]*50,device='cuda')
 for it in range(1,max(plan['steps'])+1):
  if (it-1)%8==0:
   if cfg['dyn'] or cfg['tail']:
    z=e.score(x[:1492],True)
    hardn=(z[::2].argsort(descending=True)*2).tolist()
    hardp=(z[1::2].argsort()*2+1).tolist()
   if cfg['tail']:tailidx=hardn[:math.ceil(746*cfg['tail']/100)]
  k=cfg['ratio']//2
  if cfg['dyn']:
   N=rng.choices(range(0,1492,2),k=20)+rng.choices(hardn[:187],k=30)
   P=rng.choices(range(1,1492,2),k=25)+rng.choices(hardp[:187],k=25)
   rng.shuffle(N);rng.shuffle(P)
   N=N[:50-k];P=P[:50-k]
  else:
   N=rng.choices(range(0,1492,2),k=50-k);P=[j+1 for j in N]
  N.extend(rng.choices(pool[0],k=k));P.extend(rng.choices(pool[1],k=k))
  idx=[j for pair in zip(N,P)for j in pair];seen.update(idx);sampled.update(int(j>=1492)for j in idx)
  assert len(idx)==100 and sampled[1]==it*cfg['ratio']
  e.train();opt.zero_grad(set_to_none=True)
  block=x[idx+(tailidx if cfg['tail']else [])]
  def predict():
   z,q=e.forward(block)
   return z[:100],objective(z[:100],q[:100],y,cfg,z[100:]if cfg['tail']else None)
  z,loss=predict()
  if cfg['rdrop']:
   w,t=predict();loss=.5*(loss+t)+.5*symmetric(z,w)
  loss.backward()
  if it==1:
   grads={n:p.grad.norm().item() if p.grad is not None else None for n,p in e.params.items()}
   print(name,'step1 gradients',grads)
   # The same key bias is added to both options. Their logit difference cancels it.
   assert all(v is not None and math.isfinite(v) and (v>0 or n=='head.k.bias') for n,v in grads.items()),grads
   dump(where/'first_gradients.json',grads)
  torch.nn.utils.clip_grad_norm_(list(e.params.values()),1.,error_if_nonfinite=True);opt.step()
  losses.append(loss.item())
  if it in plan['steps']:
   vals=dv.score().tolist();dev_scores={r['key']:s for r,s in zip(jl('dev.jsonl'),vals)}
   dump(where/f'dev{it}.json',dev_scores);torch.save(e.state(),where/f's{it}.pt')
   for c in (.10,.05):out.append(fit(dev_scores,name,it,c))
 print(time.strftime('%T'),name,'dev TP/FP/X/step',[(r['tp'],r['fp'],r['wrong'],r['step'])for r in [best(out,c)for c in (.1,.05)]],flush=True)
 dump(where/'train.json',dict(name=name,config=cfg,loss=losses,seed=seed,seconds=time.monotonic()-start,seen=len(seen),seen_real=sum(j>=1492 for j in seen),real_draws=sampled[1],draws=sum(sampled.values()),params=sum(v.numel() for v in e.params.values())))
 return out
def conf(tail=0,ratio=0,dyn=False,con=False,rdrop=False):
 return dict(tail=tail,ratio=ratio,dyn=dyn,con=con,rdrop=rdrop)
def pick(rs,c):
 return min((r for r in rs if r['cap']==c),key=lambda r:sortkey(r)[:4])
def main():
 for k,v in read('cache_meta.json')['sha256'].items():assert sha(k)==v,k
 pool=build_labels()
 cache=torch.load('inputs_cache.pt',weights_only=True,map_location='cpu')
 x=torch.cat([cache['train'],cache['real']]).cuda();dv=cache['dev'].cuda()
 assert len(x)==1492+len(jl(data/'pairs.jsonl'))
 e=Engine();initial=e.state();dv=Exact(e,'dev',cache)
 cfgs={'C':conf(),'E2':conf(dyn=True),**{f'E3_{h}':conf(tail=h)for h in (5,10,20)},'E4':conf(con=True),**{f'E5_{h}':conf(ratio=h)for h in (30,50,70,100)},'E6':conf(rdrop=True)}
 if len(sys.argv)>1 and sys.argv[1]=='dry':return
 rec=existing();mainbest=lambda name:best(rec[name],.1)
 def trial(n,cfg,seed=plan['seed']):
  guard();rec[n]=run(e,initial,x,dv,pool,cfg,n,seed)
 for name,cfg in cfgs.items():trial(name,cfg)
 top=lambda labels:pick([mainbest(n)for n in labels],.1)['method']
 et=top(['E3_5','E3_10','E3_20']);er=top(['C','E5_30','E5_50','E5_70','E5_100'])
 cfgs['E7']=conf(tail=cfgs[et]['tail'],ratio=cfgs[er]['ratio'],con=mainbest('E4')['tp']>mainbest('C')['tp'],dyn=True,rdrop=True)
 print('combo',cfgs['E7']);trial('E7',cfgs['E7'])
 choices={};selected={};grid=['E1']+list(cfgs)
 for tag,c in [('main',.1),('tight',.05)]:
  chosen=pick([best(rec[n],c)for n in grid],c)
  choices[tag]=chosen['method']
  selected[tag]=pick([best(rec[n],c)for n in cfgs],c)['method']
 for name in dict.fromkeys(selected.values()):
  trial('repeat_'+name,cfgs[name],plan['repeat_seed'])
 locked={}
 for tag,cap in [('main',.1),('tight',.05)]:
  rows={k:best(v,cap)for k,v in rec.items() if not k.startswith('repeat_')}
  for k,v in rec.items():
   if k.startswith('repeat_'):rows[k]=next(r for r in v if r['cap']==cap and r['step']==rows[k[7:]]['step'])
  locked[tag]=dict(choice=choices[tag],records=rows,short_winner=selected[tag])
 def dev(n,b):
  if n=='nli':return read(pilot/'runs/deberta/nli.json')
  if n=='old':return read(v2/f'run/e{b}.json')
  if n=='loss':return read(previous/f'loss/e{b}.json')
  if n=='E0':return read(previous/'hard/e1.json')
  if n=='E1':return read(f'E1/e{b}.json')
  return read(f'runs/{n}/dev{b}.json')
 mid={n:fit(dev(n,b['step']),n,b['step'],.075) for n,b in locked['main']['records'].items()}
 locked['mid']=dict(choice=choices['main'],records=mid,short_winner=selected['main'])
 for tag,r in locked.items():
  print('selected',tag,r['records'][r['choice']])
 dump('locked.json',locked)
 csvout('grid.csv',[row for r in rec.values()for row in r])
 files=['locked.json','grid.csv','train_grid.py','engine.py','exact.py','plan.json','sensitivity.txt','select_dev.py',data/'consensus.csv',data/'vote_a.csv',data/'vote_b.csv','cache_meta.json','dev.jsonl','test_inputs.jsonl','base_freeze.json']
 for n in set(cfgs)|{n for n in rec if n.startswith('repeat_')}:
  files+=list(Path('runs',n).glob('*.pt'))+list(Path('runs',n).glob('*.json'))
 for ep in {r['records']['E1']['step'] for r in locked.values()}:
  files+=list(Path('E1',f'epoch{ep}').glob('adapter*'))+[f'E1/epoch{ep}/head.pt',f'E1/full{ep}.json']
 dump('locked_hashes.json',{str(k):sha(k)for k in files})
 # Only now score held inputs from the frozen prefix. A full forward pass is checked for each selected export.
 sets=jl('dev.jsonl')+jl('test_inputs.jsonl')
 e.restore(initial);xx=Exact(e,'test',cache);saved={}
 for tag,r in locked.items():
  for n,b in r['records'].items():
   if n in ('nli','old','loss','E0','E1'):continue
   step=b['step'];root=Path('runs',n)
   e.restore(torch.load(root/f's{step}.pt',weights_only=True))
   if (n,step)not in saved:
    scores={r['key']:v for r,v in zip(sets,torch.cat([dv.score(),xx.score()]).tolist())}
    assert all(scores[k]==s for k,s in dev(n,step).items())
    dest=root/f'full{step}.json';dump(dest,scores);saved[n,step]=sha(dest)
   if n==r['choice']:e.save(root/f'epoch{step}')
 paths={str(Path('runs',k)/f'full{s}.json'):v for (k,s),v in saved.items()}
 for tag,r in locked.items():
  n=r['choice'];step=r['records'][n]['step']
  d=(Path('E1')if n=='E1' else Path('runs',n))/f'epoch{step}'
  for f in ['adapter_model.safetensors','head.pt','adapter_config.json']:paths[str(d/f)]=sha(d/f)
 dump('scores_hashes.json',paths)
 print('completed',len(saved),'score vectors')
if __name__=='__main__':main()
