"""Replay the final pointwise MLP with the exact original CUDA GEMM shapes."""
from engine import *
from resources.kev_model import rows_of
class Exact:
 def __init__(self,e,tag,cache):
  self.e=e
  x=cache[tag].cuda()
  examples=jl('dev.jsonl'if tag=='dev'else 'test_inputs.jsonl')
  seq=[]
  for v in examples:
   r,_=to_record(SystemOneRequest(**v['request']))
   q=e.m.encode(e.tok,r,strict=True,max_state=1280,max_branch=1536)
   s,sp,rows=rows_of(q);assert len(rows)==1 and len(s)+len(rows[0]['ids'])==len(q['ids'])
   seq.append(q)
  order=sorted(range(len(seq)),key=lambda i:len(seq[i]['ids']))
  self.inv=torch.tensor(order,device='cuda').argsort()
  self.blocks=[]
  for j in range(0,len(order),12):
   ix=order[j:j+12]
   B,T=len(ix),max(len(seq[i]['ids'])for i in ix)
   who=torch.arange(B,device=x.device)[:,None]
   pos=torch.tensor([[seq[i]['decide_idx'][0],*seq[i]['opt_idx'][0]]for i in ix],device=x.device)
   self.blocks.append((x[ix],B,T,who,pos))
  raw=self.score().cpu();old=cache[tag+'_scores']
  delta=(old-raw).abs()
  info=dict(changed=int((delta>0).sum()),maxdiff=delta.max().item(),n=len(raw))
  print('full-shape check',tag,info,flush=True);dump(f'exact_{tag}.json',info)
  assert torch.equal(raw,old)
 @torch.no_grad()
 def score(self):
  e=self.e;e.m.eval();out=[]
  with torch.autocast('cuda',dtype=torch.bfloat16):
   for tokens,B,T,who,pos in self.blocks:
    x=tokens.new_zeros(B,T,1024);x[who,pos]=tokens
    h=e.core.norm(x+e.block.mlp(e.block.post_attention_layernorm(x)))[who,pos].float()
    z=torch.stack([e.m.head(r[0],r[1:]).float()for r in h])
    out.append(z[:,1]-z[:,0])
  return torch.cat(out)[self.inv]
