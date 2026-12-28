"""The layer split changes training only. Inference is an unchanged Kev model."""
import re
def groups(m,cfg):
 parts={0:[],1:[],2:[]};total=0;frozen=0
 for n,p in m.named_parameters():
  if not p.requires_grad:continue
  total+=p.numel()
  if n.startswith('head.'):
   parts[2].append(p);continue
  hit=re.search(r'\.layers\.(\d+)\.',n)
  assert hit and 'lora_'in n,n
  layer=int(hit.group(1));assert 0<=layer<24
  if layer<12:
   p.requires_grad_(False);frozen+=p.numel()
  else:parts[int(layer>=18)].append(p)
 assert total==11347456 and frozen>0 and all(parts.values())
 rates=[.6,1.,1.8]
 out=[dict(params=parts[j],lr=cfg['lr']*rates[j])for j in parts]
 print('frozen_lora',frozen,'updated',total-frozen,'groups',[(g['lr'],sum(p.numel()for p in g['params']))for g in out],flush=True)
 from solo_common import dump
 dump('layers/optimizer_groups.json',dict(before_freeze=total,frozen=frozen,updated=total-frozen,layers=[{'name':n,'learning_rate':g['lr'],'count':sum(p.numel() for p in g['params'])}for n,g in zip(['12:18','18:24','pointer_head'],out)]))
 return out

