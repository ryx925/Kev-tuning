from core import *
import torch,transformers
from transformers import AutoTokenizer,AutoModelForSequenceClassification
n=here.parent/'nli_activity_4b';P=read(here/'pairs.json')
def infer(model,framed=False):
 info=read(n/f'{model}_verified.json')
 path=n/'weights'/model
 assert sha(path/'model.safetensors')==info['sha256']['model.safetensors']
 net=AutoModelForSequenceClassification.from_pretrained(path,local_files_only=True).to('cuda').eval()
 tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
 idx,=[int(i)for i,v in net.config.id2label.items()if v.lower()=='entailment']
 def k(x,f):
  z=x[f]
  return f"{x['actor'].split(' / ')[-1]}'s action: {z}." if framed else z
 keys=[(k(x,'g'),k(x,'p'))for x in P]
 work=sorted(set(keys)|{(b,a) for a,b in keys},key=lambda q:(len(q[0])+len(q[1]),q))
 result={};t=time.time();maxl=0
 with torch.inference_mode():
  for j in range(0,len(work),96):
   batch=work[j:j+96]
   data=tok([v[0]for v in batch],[v[1]for v in batch],padding=True,truncation=False,return_tensors='pt')
   maxl=max(maxl,data.input_ids.shape[-1]);assert maxl<=512
   scores=net(**data.to('cuda')).logits.float().softmax(-1)[:,idx].tolist()
   assert all(math.isfinite(x)for x in scores)
   result.update(zip(batch,scores,strict=True))
 meta=dict(model=info['repo'],revision=info['commit'],framed=framed,entailment=idx,weights=str(net.dtype),batch=96,gpu=torch.cuda.get_device_name(),directions=len(work),max_len=maxl,seconds=time.time()-t)
 tag='framed' if framed else model
 ss=[[result[a,b],result[b,a]]for a,b in keys]
 if tag=='base':
  existing={(v['gold'],v['pred']):(v['g2p'],v['p2g'])for v in rows(orig/'nli/raw_nli.jsonl')}
  assert set(existing)=={k_ for k_,x in zip(keys,P)if x['split']=='test'}
  meta['threshold_drift']=sum((min(ss[i])>=.68)!=(min(existing[keys[i]])>=.68) for i,x in enumerate(P) if x['split']=='test')
 dump(here/f'{tag}.json',dict(meta=meta,scores=ss,sha=sha(here/'pairs.json')))
 print(tag,meta,flush=True)
if __name__=='__main__':
 for name in ('base','small','distil','framed'):
  infer('base',True) if name=='framed' else infer(name)

