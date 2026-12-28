"""Read only state & instructions for binary inference. Use recorded BF16 settings."""
from pathlib import Path
import sys,os,json,argparse,hashlib
import torch,peft
from resources.kev_model import DecisionModel,load_tokenizer
from resources.kev_api import SystemOneRequest,to_record
from safetensors.torch import load_file
def read(p):return json.loads(Path(p).read_bytes())
def predict(model_dir,items):
 torch.manual_seed(1227)
 cfg=read('locked.json')['kev']
 ck=model_dir/f"epoch{cfg['epoch']}"
 info=torch.load(ck/'head.pt',weights_only=True,map_location='cpu')
 base='resources/qwen'
 assert info['base_revision']==read('resources/qwen.json')['sha']
 tok=load_tokenizer(base)
 net=DecisionModel(base,tok,'cuda',lora=info['lora'],head_dim=info['head_dim'])
 net.lm.config.use_cache=False
 net.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs=dict(use_reentrant=False))
 w=load_file(str(ck/'adapter_model.safetensors'))
 peft.set_peft_model_state_dict(net.lm,w)
 got=peft.get_peft_model_state_dict(net.lm)
 assert set(w)==set(got) and len(w)==372 and all(torch.equal(got[k].cpu(),v) for k,v in w.items())
 net.head.load_state_dict(info['head']);net.head.temperature=info['temperature']
 net.eval()
 xs=[]
 for x in items:
  req=x['request']
  assert list(req['questions'])==['accept'] and 'label' not in req['questions']['accept']
  rec,_=to_record(SystemOneRequest(**req))
  xs.append(net.encode(tok,rec,strict=True,max_state=1024,max_branch=1280))
 order=sorted(range(len(xs)),key=lambda i:len(xs[i]['ids']))
 result=[None]*len(xs)
 with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
  for k in range(0,len(order),12):
   batch=order[k:k+12]
   z=net.forward_batch([xs[i] for i in batch])
   for i,p in zip(batch,torch.stack([t[0].float() for t in z]).softmax(-1)[:,1].tolist()):
    result[i]=dict(key=items[i]['key'],p=p,accept=p>=cfg['threshold'])
 return result
if __name__=='__main__':
 os.chdir(Path(__file__).resolve().parent)
 a=argparse.ArgumentParser()
 a.add_argument('--input',default='data/eval_inputs.jsonl')
 a.add_argument('--output',default='reloaded.jsonl')
 a.add_argument('--check',action='store_true')
 args=a.parse_args()
 root=Path('runs/kev');cfg=read('locked.json')['kev']
 items=[json.loads(l) for l in Path(args.input).read_bytes().splitlines() if l]
 out=predict(root,items)
 if args.check:
  ref=read(root/f"e{cfg['epoch']}.json")
  assert {r['key'] for r in out}==ref.keys()
  print('checked',len(out),'max probability change',max(abs(r['p']-ref[r['key']]) for r in out),'decision changes',sum(r['accept']!=(ref[r['key']]>=cfg['threshold'])for r in out))
 Path(args.output).write_text(''.join(json.dumps(x)+'\n' for x in out))
