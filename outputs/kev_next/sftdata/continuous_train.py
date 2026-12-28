# The slow and continuous paths share checkpoint, tokenizer, prompt and sampling distribution.
# Run inference only on IDs for which the previous run did not finish writing predictions.
import importlib.util
from pathlib import Path
import sys,os
os.chdir(Path(__file__).resolve().parent)
# Load shared routines through the normal module, without executing its outer loop.
from train_infer import *
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.integrations.sdpa_attention import sdpa_attention_forward
import torch.nn.functional as F
from collections import deque
def grouped(module,q,k,v,mask,dropout=0.,scaling=None,**kwargs):
 if q.shape[2]!=1:
  return sdpa_attention_forward(module,q,k,v,mask,dropout=dropout,scaling=scaling,**kwargs)
 # Four query heads share each KV head. Treat them as four queries into one identical masked sequence.
 b,h,_,d=q.shape
 z=F.scaled_dot_product_attention(q.reshape(b,k.size(1),h//k.size(1),d),k,v,attn_mask=mask,dropout_p=0.,is_causal=False,scale=scaling)
 return z.reshape(b,1,h,d),None
ALL_ATTENTION_FUNCTIONS.register('grouped_ryx',grouped)
def toggle(v):model.config._attn_implementation='grouped_ryx' if v else 'sdpa'
class Slots:
 def __init__(self,B,T):
  self.B=B;self.T=T
  self.mem=torch.zeros(36,2,B,8,T,128,device='cuda',dtype=torch.bfloat16)
  self.pos=torch.zeros(B,1,device='cuda',dtype=torch.long)
  self.x=torch.full_like(self.pos,tok.pad_token_id)
  self.range=torch.arange(T,device='cuda')
 def get_seq_length(self,*args):return 0
 def update(self,k,v,j,*args,**kwargs):
  dst=self.mem[j]
  idx=self.pos.view(self.B,1,1,1).expand(-1,8,1,128)
  dst[0].scatter_(2,idx,k)
  dst[1].scatter_(2,idx,v)
  return dst[0],dst[1]
 def forward(self):
  valid=(self.range[None,:]<=self.pos)[:,None,None,:]
  return model(input_ids=self.x,position_ids=self.pos,past_key_values=self,use_cache=True,attention_mask={'full_attention':valid},logits_to_keep=1).logits[:,-1].float()
 def fill(self,slots,input_ids):
  # Pad on the right. The final nonpadding token is sent through the captured decode graph.
  ii=[x[:-1] for x in input_ids];m=max(map(len,ii))
  x=torch.tensor([v+[tok.pad_token_id]*(m-len(v))for v in ii],device='cuda')
  # Causal prefill ensures right padding cannot affect the true prefix.
  out=model.model(input_ids=x,use_cache=True)
  for j,layer in enumerate(out.past_key_values.layers):
   for k,slot in enumerate(slots):
    n=len(ii[k])
    self.mem[j,0,slot,:,:n].copy_(layer.keys[k,:,:n])
    self.mem[j,1,slot,:,:n].copy_(layer.values[k,:,:n])
  self.pos[slots,0]=torch.tensor(list(map(len,ii)),device='cuda')
  self.x[slots,0]=torch.tensor([v[-1]for v in input_ids],device='cuda')
 def capture(self):
  stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
  with torch.cuda.stream(stream):
   for _ in range(3):self.forward()
  torch.cuda.current_stream().wait_stream(stream)
  self.graph=torch.cuda.CUDAGraph()
  with torch.cuda.graph(self.graph):self.logits=self.forward()
 def decode(self):
  self.graph.replay()
  return self.logits
def write_completed(out):
 if not out:return
 assert not set(r['id'] for r in out)&done
 tmp=path.with_suffix('.tmp')
 tmp.write_bytes((path.read_bytes() if path.exists() else b'')+''.join(json.dumps(x)+'\n' for x in out).encode())
 tmp.replace(path)
 done.update(x['id'] for x in out)
 print(time.strftime('%H:%M:%S'),'completed',len(done),'peak',round(torch.cuda.max_memory_allocated()/2**30,2),'tokens',sum(x['new_tokens']for x in out),'lengths',[x['new_tokens']for x in out],flush=True)
@torch.inference_mode()
def run_batch(waiting,B,T,verify=False):
 tic=time.monotonic()
 toggle(True)
 cache=Slots(B,T)
 cache.capture()
 if verify:
  # Fixed validation of both static-cache logits and masked, unequal prefix lengths.
  ids=[jobs[0][1],jobs[len(jobs)//2][1],jobs[-1][1]]
  cache.fill([0,1,2],ids)
  out=cache.decode().clone()
  toggle(False)
  with torch.no_grad():
   for i,seq in enumerate(ids):
    z=model(input_ids=torch.tensor([seq],device='cuda'),use_cache=False,logits_to_keep=1).logits[0,-1].float()
    cos=F.cosine_similarity(out[i],z,dim=0).item()
    print('prefill check',i,len(seq),'cosine',cos,'argmax',int(out[i].argmax()),int(z.argmax()),flush=True)
    assert cos>.99 and z.argmax()==out[i].argmax()
  toggle(True)
  z=cache.forward();assert (z[:3]-out[:3]).abs().max()<.002
  # Teacher-forced continuation, reusing the same three caches.
  for _ in range(4):
   nxt=out[:3].argmax(-1);cache.x[:3,0]=nxt;cache.pos[:3]+=1
   for i,x in enumerate(nxt.tolist()):ids[i]=ids[i]+[x]
   out=cache.decode().clone()
  toggle(False)
  for i,v in enumerate(ids):
   pred=model(input_ids=torch.tensor([v],device='cuda'),use_cache=False,logits_to_keep=1).logits[0,-1].float()
   cos=F.cosine_similarity(out[i],pred,dim=0).item()
   print('decode check',i,'cosine',cos,'argmax',int(out[i].argmax()),int(pred.argmax()),flush=True)
   assert cos>.99
  toggle(True)
 active={};left=deque();free=list(range(B));cnt=0;written=[]
 step=0
 while active or waiting:
  if not active or (waiting and (len(free)>=3 or step%96==0)):
   while free and waiting:
    todo=[free.pop() for _ in range(min(len(free),len(waiting),2 if T<3500 else 1))]
    for j in todo:active[j]=waiting.popleft()
    cache.fill(todo,[active[j]['ids']+active[j]['ts'] for j in todo])
  if step%384==0:
   thermal()
   print('iter',step,'active',len(active),'tokens/sec',round(cnt/(time.monotonic()-tic+.01),1),'deferred',len(left),flush=True)
  z=cache.decode()
  prob=(z/.7).softmax(-1)
  x=(prob/torch.empty_like(prob).exponential_()).argmax(-1,keepdim=True)
  cache.x.copy_(x);cache.pos.add_(1).clamp_(max=T-1)
  for j,u in enumerate(x[:,0].tolist()):
   if j not in active:continue
   cnt+=1
   v=active[j];v['ts'].append(u);ts=v['ts']
   if u in stops or len(ts)>=4608:
    written.append(dict(id=v['id'],raw_output=tok.decode(ts,skip_special_tokens=True),new_tokens=len(ts),hit_token_limit=u not in stops,prompt_tokens=len(v['ids']),batch_size=B,cache_tokens=T,batch_seed=seed,engine='continuous-v1'))
   elif len(v['ids'])+len(ts)>T:
    left.append(v)
   else:continue
   del active[j];free.append(j)
  step+=1
  if len(written)>=8 or (step%200==0 and written):write_completed(written);written=[]
  if Path('pause_after_batch').exists() and not waiting:break
 write_completed(written)
 print('pass',B,T,round(time.monotonic()-tic,1),'num_tokens',cnt,'left',len(left),flush=True)
 return left
if __name__=='__main__':
 start=len(done)
 waiting=deque(dict(id=i,ids=v,ts=[]) for i,v in jobs if i not in done)
 seed=42+start;torch.manual_seed(seed)
 meta=dict(seed=seed,input_ids=[r['id'] for r in waiting],previous=start,cache=[[12,2400],[6,4608],[4,6400]],version='continuous-v1',file=sha256(Path(__file__)))
 Path(f'continuous_{part}_{start}.json').write_text(json.dumps(meta,indent=1))
 for u,(b,t) in enumerate(meta['cache']):
  if not waiting:break
  waiting=run_batch(waiting,b,t,u==0)
  gc.collect();torch.cuda.empty_cache()
 assert len(done)==n and not waiting
 print('finished',len(done))


