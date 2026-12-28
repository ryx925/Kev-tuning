from solo_common import *
import torch
from solo_loss import objectives
from torch.nn import functional as F
from safetensors import safe_open
def main():
 torch.manual_seed(1228);torch.set_num_threads(1)
 for n in (1,2,3,4):
  target=torch.tensor([0,1]*n)
  z=torch.randn(2*n,2,dtype=torch.float64,requires_grad=True)
  score=z[:,1]-z[:,0]
  b=F.cross_entropy(z,target,label_smoothing=.08)+.15*F.softplus(1+score[::2]-score[1::2]).mean()
  out=objectives(z,target,'base')[0]
  assert torch.equal(out,b)
  assert torch.equal(torch.autograd.grad(out,z,retain_graph=True)[0],torch.autograd.grad(b,z)[0])
  y=objectives(z,target,'tail')[0];g=torch.autograd.grad(y,z)[0];assert g.isfinite().all()
  assert torch.allclose(y,objectives(z+42,target,'tail')[0])
  assert torch.allclose(y,objectives(z.view(n,2,2).flip(0).reshape(-1,2),target,'tail')[0])
  assert torch.autograd.gradcheck(lambda u:objectives(u,target,'tail')[0],(z,),eps=1e-6,atol=1e-4)
 data=torch.tensor([[0.,.1],[0.,1.],[0.,.2],[0.,1.],[0.,.3],[0.,1.],[0.,.4],[0.,1.]],requires_grad=True)
 grad=torch.autograd.grad(objectives(data,target,'tail')[0],data)[0][:,1]
 assert grad[::2].argmax().item()==3 and grad[1::2].max()<0
 print('Matched old loss and its gradients. Checked numerical gradients, pair permutation, common logit shift, finite values on 1..4 pairs and worst negative.')
 def meta(fn):
  return safe_open(str(fn),framework='pt',device='cpu')
 base=meta(pilot/'resources/kev/adapter_model.safetensors')
 m={}
 for tag in ['loss','hard','layers']:
  for ep in [1,2]:
   path=Path(tag,f'epoch{ep}/adapter_model.safetensors')
   if not path.exists():continue
   a=meta(path);assert len(base.keys())==len(a.keys())==372
   same=Counter();updated=Counter();tot=0
   for k in base.keys():
    layer=int(re.search(r'\.layers\.(\d+)\.',k).group(1))
    side='bottom12'if layer<12 else 'top12'
    p=base.get_tensor(k);q=a.get_tensor(k)
    assert torch.isfinite(q).all()
    if torch.equal(p,q):same[side]+=1
    else:updated[side]+=1;tot+=q.numel()
   assert updated['top12']>0 and (updated['bottom12']==0)==(tag=='layers')
   m[tag+str(ep)]=dict(updated_tensors=updated,unchanged_tensors=same,changed_lora_params=tot)
   print(tag,ep,m[tag+str(ep)])
 dump('checks.json',dict(loss_and_gradient=True,batches_tested=[1,2,3,4],largest_negative_gradient=True,weights=m))
if __name__=='__main__':main()
