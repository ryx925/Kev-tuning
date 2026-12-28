"""Full-batch, top-decile training of the existing pointer head. No new parameters."""
from select_dev import *
from solo_train import DecisionModel,load_tokenizer,SystemOneRequest,to_record,peft,torch,load_file,guard
from torch.nn import functional as F
import time,shutil
path=Path('head');path.mkdir(exist_ok=True)
def main():
 cfg=read('head_plan.json');torch.manual_seed(cfg['seed']);start=time.perf_counter()
 base=pilot/'resources/qwen';checkpoint=Path(cfg['start'])
 tok=load_tokenizer(str(base))
 model=DecisionModel(str(base),tok,'cuda',lora=16,dtype=torch.float32,head_dim=256)
 model.lm.config.use_cache=False
 state=torch.load(checkpoint/'head.pt',map_location='cpu',weights_only=True)
 w=load_file(str(checkpoint/'adapter_model.safetensors'));peft.set_peft_model_state_dict(model.lm,w)
 got=peft.get_peft_model_state_dict(model.lm);assert len(w)==372 and got.keys()==w.keys()and all(torch.equal(v,got[k].cpu())for k,v in w.items())
 model.head.load_state_dict(state['head']);model.head.temperature=1.
 model.lm.requires_grad_(False);model.eval();head=model.head
 assert sum(v.numel()for v in model.parameters()if v.requires_grad)==524800
 train=jl('expanded.jsonl');dev=jl('dev.jsonl');ys=[int(r['questions']['accept'].pop('label'))for r in train]
 assert ys==[0,1]*746
 def encode(rows):
  seq=[]
  for x in rows:
   assert 'label'not in x['questions']['accept']
   rec,md=to_record(SystemOneRequest(**x));assert md[0]['keys']==['false','true']
   seq.append(model.encode(tok,rec,strict=True,max_state=1280,max_branch=1536))
  return seq
 @torch.no_grad()
 def features(rows):
  seq=encode(rows);order=sorted(range(len(seq)),key=lambda i:len(seq[i]['ids']));tensors=[];scores=[]
  def tap(m,args):
   d,p=args
   tensors.append(torch.cat((d[None,:],p),dim=0).detach().float())
  h=head.register_forward_pre_hook(tap)
  with torch.autocast('cuda',dtype=torch.bfloat16):
   for i in range(0,len(order),12):
    if i%240==0:guard()
    out=model.forward_batch([seq[j]for j in order[i:i+12]])
    scores.extend(v[0].float()for v in out)
  h.remove();assert len(tensors)==len(scores)==len(seq)
  inv=torch.tensor(order,device='cuda').argsort()
  return torch.stack(tensors)[inv].contiguous(),torch.stack(scores)[inv]
 # Reproduce the legacy validation batches including their lengths and padding.
 # The old baseline scored 593 unlabeled rows in one length-sorted call.
 # Only the 211 original dev rows survive this check. No held-out votes are available to training.
 original=jl(v2/'v2_eval.jsonl')
 legacy,old_logits=features([r['request'] for r in original])
 lookup={r['key']:i for i,r in enumerate(original)}
 assert all(original[lookup[r['key']]]==r for r in dev)
 idx=[lookup[r['key']] for r in dev]
 initial=read(v2/'run/e1.json')
 drift=max(abs(initial[r['key']]-s)for r,s in zip(dev,(old_logits[idx,1]-old_logits[idx,0]).tolist()))
 print('pretrained adapter same-batch drift',drift,flush=True)
 assert drift<1.e-5
 del legacy,old_logits
 v,dscore=features([r['request']for r in dev])
 initial=read(v2/'run/e1.json')
 old=(dscore[:,1]-dscore[:,0]).tolist()
 changed=[abs(initial[r['key']]-s)for r,s in zip(dev,old)]
 print('isolated validation batch drift',max(changed),sum(t>0 for t in changed),'threshold flips',sum((initial[r['key']]>=1.4375)!=(s>=1.4375) for r,s in zip(dev,old)),flush=True)
 x,_=features(train)
 print('extracted',x.shape,'same batching matches v2; seconds',time.perf_counter()-start,flush=True)
 targets=torch.tensor(ys,device='cuda')
 opt=torch.optim.AdamW(head.parameters(),lr=cfg['lr'],weight_decay=.01)
 def logits(feat):
  # Vectorized native PointerHead for optimization only.
  q=head.q(feat[:,0]);k=head.k(feat[:,1:])
  return (q[:,None]*k).sum(-1)*head.scale
 @torch.no_grad()
 def infer(feat):
  with torch.autocast('cuda',dtype=torch.bfloat16):
   z=torch.stack([head(r[0],r[1:]).float()for r in feat])
  return (z[:,1]-z[:,0]).tolist()
 assert infer(v)==old
 trials=[];labels=validation();losses=[];train_start=time.perf_counter()
 for step in range(1,max(cfg['steps'])+1):
  opt.zero_grad(set_to_none=True);z=logits(x);d=z[:,1]-z[:,0];neg,pos=d[::2],d[1::2]
  worst=neg.topk(math.ceil(.10*len(neg))).values
  ce=F.cross_entropy(z,targets,label_smoothing=.08)
  pair=F.softplus(1+neg-pos).mean()
  tail=F.softplus(1.5+worst[:,None]-pos[None,:]).mean()
  loss=ce+.15*pair+.35*tail
  loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True);opt.step()
  losses.append(dict(step=step,ce=ce.item(),pair=pair.item(),tail=tail.item(),total=loss.item()))
  if step not in cfg['steps']:continue
  scores=dict(zip((r['key']for r in dev),infer(v)))
  dump(path/f'e{step}.json',scores)
  ck=path/f'epoch{step}';ck.mkdir(exist_ok=True)
  for f in ('adapter_model.safetensors','adapter_config.json'):shutil.copy2(checkpoint/f,ck/f)
  torch.save(dict(state,head=head.state_dict(),temperature=1.),ck/'head.pt')
  for cap in [.1,.05]:
   ts={scores[r['key']]for r in labels if r['vote']in ('Y','N','X')}
   trial=[]
   for t in ts|{max(ts)+1}:
    m=metrics(labels,scores,t)
    if m['fpr']<=cap and m['wrong_rate']<=cap:trial.append(dict(method='head',epoch=step,cap=cap,threshold=t,**m))
   best=min(trial,key=lambda a:(a['fn'],a['fp'],a['wrong'],-a['threshold']));trials.append(best)
   print('dev',step,cap,best['tp'],best['fp'],best['wrong'],best['threshold'],flush=True)
 duration=time.perf_counter()-train_start
 csvout(path/'steps.csv',losses);csvout(path/'dev.csv',trials)
 choice={budget:min((a for a in trials if a['cap']==cap),key=lambda a:(a['fn'],a['fp'],a['wrong'],a['epoch']))for budget,cap in [('main',.1),('tight',.05)]}
 dump(path/'locked.json',choice)
 dump(path/'evidence.json',dict(same_batch_drift=drift,regrouped_maxdiff=max(changed),regrouped_changed=sum(t>0 for t in changed),trainable=524800,train=len(x),worst_negatives=len(worst),freeze_sec=time.perf_counter()-start,train_loop_sec=duration,peak_mib=torch.cuda.max_memory_allocated()/2**20,sha={str(p):sha(p) for p in ['solo_head.py','head_plan.json','expanded.jsonl','dev.jsonl',checkpoint/'head.pt',checkpoint/'adapter_model.safetensors',path/'locked.json']+[path/f"epoch{e['epoch']}"/'head.pt'for e in choice.values()]}))
 print('dev locked',choice,flush=True)
 # Only now load unseen model inputs and persist final scores. No test labels.
 others=jl('test_inputs.jsonl')
 h,_=features([r['request']for r in others])
 for step in sorted({a['epoch']for a in choice.values()}):
  ck=path/f'epoch{step}'
  head.load_state_dict(torch.load(ck/'head.pt',map_location='cpu',weights_only=True)['head'])
  out=dict(zip([r['key']for r in dev+others],infer(v)+infer(h)))
  assert all(out[k]==s for k,s in read(path/f'e{step}.json').items())
  dump(path/f'full{step}.json',out)
  dump(path/f'reload{step}.json',dict(epoch=step,n=len(out),dev_max_drift=0.,sha=sha('test_inputs.jsonl'),adapter=sha(ck/'adapter_model.safetensors'),head=sha(ck/'head.pt')))
 print('completed',time.perf_counter()-start,flush=True)
if __name__=='__main__':main()
