"""Cache the three readout positions before the final position-wise MLP. Frozen prefix only."""
from select_dev import *
from solo_train import DecisionModel,load_tokenizer,SystemOneRequest,to_record,peft,torch,load_file,guard
from torch.nn import functional as F
from judge import loc
import time
data=Path('sftdata')
source=previous/'expanded.jsonl'
def realrows():
 pairs=jl(data/'pairs.jsonl');docs={r['id']:r['text']for r in jl(data/'inputs.jsonl')}
 assert [x['no']for x in pairs]==list(range(1,len(pairs)+1))
 question=jl('dev.jsonl')[0]['request']['questions']
 return [dict(state=dict(passage=loc(docs[r['id']],r['g'],r['actor']),actor=r['actor'],reference_activity=r['g'],candidate_activity=r['p']),questions=question)for r in pairs]
class Engine:
 def __init__(self,adapter=Path(plan['E0'])):
  base=pilot/'resources/qwen'
  self.tok=load_tokenizer(str(base))
  self.m=m=DecisionModel(str(base),self.tok,'cuda',lora=16,dtype=torch.float32,head_dim=256)
  m.lm.config.use_cache=False
  self.ck=torch.load(adapter/'head.pt',map_location='cpu',weights_only=True)
  assert self.ck['base_revision']==read(pilot/'resources/qwen.json')['sha']
  w=load_file(str(adapter/'adapter_model.safetensors'));peft.set_peft_model_state_dict(m.lm,w)
  got=peft.get_peft_model_state_dict(m.lm);assert len(w)==372 and w.keys()==got.keys() and all(torch.equal(v,got[k].cpu())for k,v in w.items())
  m.head.load_state_dict(self.ck['head']);m.head.temperature=1.
  m.requires_grad_(False);m.eval()
  core=m.lm.get_base_model()
  self.core=getattr(core,'language_model',core)
  self.block=self.core.layers[-1]
  assert len(self.core.layers)==24
  self.block.mlp.requires_grad_(False)
  for n,p in self.block.mlp.named_parameters():p.requires_grad_('lora_' in n)
  m.head.requires_grad_(True)
  self.params={n:p for n,p in m.named_parameters()if p.requires_grad}
  assert len(self.params)==10,self.params.keys()
  print('updated',len(self.params),sum(v.numel() for v in self.params.values()),self.params.keys(),flush=True)
 def state(self):
  return {k:p.detach().cpu().clone()for k,p in self.params.items()}
 @torch.no_grad()
 def restore(self,state):
  assert state.keys()==self.params.keys()
  for k,p in self.params.items():p.copy_(state[k])
 def train(self):
  self.block.mlp.train();self.m.head.train()
 def forward(self,x,evalmode=False):
  with torch.autocast('cuda',dtype=torch.bfloat16):
   h=self.core.norm(x+self.block.mlp(self.block.post_attention_layernorm(x))).float()
   head=self.m.head
   if evalmode:
    return torch.stack([head(r[0],r[1:]).float()for r in h]),None
   q=head.q(h[:,0]);k=head.k(h[:,1:])
   return ((k*q[:,None]).sum(-1)*head.scale).float(),q.float()
 @torch.no_grad()
 def score(self,x,fast=False):
  self.m.eval()
  z=torch.cat([self.forward(v,not fast)[0]for v in x.split(128)])
  return z[:,1]-z[:,0]
 @torch.no_grad()
 def cache(self,rows,tag):
  start=time.monotonic()
  self.m.eval();seq=[]
  for x in rows:
   assert 'label'not in x['questions']['accept']
   rec,md=to_record(SystemOneRequest(**x));assert md[0]['keys']==['false','true']
   seq.append(self.m.encode(self.tok,rec,strict=True,max_state=1280,max_branch=1536))
  order=sorted(range(len(seq)),key=lambda i:len(seq[i]['ids']));tensors=[];scores=[]
  def tap(mod,args):
   tensors.append(args[0][torch.arange(len(ix),device='cuda')[:,None],pos].detach())
  handle=self.block.post_attention_layernorm.register_forward_pre_hook(tap)
  try:
   with torch.autocast('cuda',dtype=torch.bfloat16):
    for j in range(0,len(order),12):
     if j%240==0:guard();print(time.strftime('%T'),tag,j,len(rows),flush=True)
     ix=order[j:j+12];batch=[seq[i]for i in ix]
     pos=torch.tensor([[s['decide_idx'][0],*s['opt_idx'][0]]for s in batch],device='cuda')
     z=torch.stack([v[0].float()for v in self.m.forward_batch(batch)])
     scores.append(z[:,1]-z[:,0])
  finally:handle.remove()
  inv=torch.tensor(order,device='cuda').argsort()
  x=torch.cat(tensors)[inv];actual=torch.cat(scores)[inv]
  assert x.shape==(len(seq),3,1024)
  replay=self.score(x);diff=(actual-replay).abs()
  meta=dict(rows=len(rows),max_diff=diff.max().item(),changed=int((diff>0).sum()),seconds=time.monotonic()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20)
  print(tag,meta,flush=True)
  assert meta['max_diff']<.15
  return x.cpu(),actual.cpu(),meta
 def save(self,folder):
  folder.mkdir(exist_ok=True,parents=True)
  self.m.eval()
  self.m.lm.save_pretrained(folder,save_embedding_layers=False)
  self.tok.save_pretrained(folder)
  torch.save({**{k:v for k,v in self.ck.items()if k!='head'},'temperature':1.,'head':self.m.head.state_dict()},folder/'head.pt')
def cache():
 torch.manual_seed(plan['seed']);e=Engine()
 meta={};out={}
 rows=jl(source);assert [int(x['questions']['accept'].pop('label'))for x in rows]==[0,1]*746
 dev=jl('dev.jsonl');test=jl('test_inputs.jsonl')
 for tag,rs in [('dev',[r['request']for r in dev]),('train',rows),('test',[r['request']for r in test]),('real',realrows())]:
  x,raw,meta[tag]=e.cache(rs,tag)
  if tag=='dev':
   old=read(previous/'hard/e1.json')
   meta[tag]['vs_E0']=max(abs(old[r['key']]-v)for r,v in zip(dev,raw.tolist()))
   print('dev E0',meta[tag]['vs_E0'])
   assert meta[tag]['vs_E0']<1.e-6
  out[tag]=x;out[tag+'_scores']=raw
  dump('cache_meta.json',meta)
 torch.save(out,'inputs_cache.pt')
 meta['sha256']={str(p):sha(p) for p in [source,'plan.json','dev.jsonl','test_inputs.jsonl','engine.py',data/'pairs.jsonl',data/'inputs.jsonl','inputs_cache.pt',Path(plan['E0'])/'head.pt',Path(plan['E0'])/'adapter_model.safetensors']}
 dump('cache_meta.json',meta)
if __name__=='__main__':cache()
