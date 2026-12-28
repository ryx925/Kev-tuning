"""Single pass per activity pair. No network access, generation, model fusion or external scores."""
from pathlib import Path
import json,hashlib,math,argparse,os,sys,re
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb')as f:
  for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
 return h.hexdigest()
def clean(x):return ' '.join(x.split())
def loc(text,g,actor,limit=196):
 words=text.split();s=' '.join(words);ref=clean(g).lower()
 if len(words)<=limit:return s
 offset=s.lower().find(ref)
 if offset>=0:center=len(s[:offset].split())+len(ref.split())//2
 else:
  def toks(v):return set(re.findall(r'[a-z0-9]+',v.lower()))-set('the his her she that have their our yet they are was from had for and to an of at he him as you me it a in by'.split())
  a=toks(actor);q=toks(g)
  pts=[sum((2+min(10,len(t))/5 if t in q else .4 if t in a else 0) for t in toks(v))for v in words]
  center=max(range(len(words)),key=lambda i:sum(pts[i:i+26]))+13
 start=max(0,min(len(words)-limit,center-limit//2))
 return ' '.join(words[start:start+limit])


def main(args):
 import torch,peft
 from safetensors.torch import load_file
 from resources.kev_api import SystemOneRequest,to_record
 from resources.kev_model import DecisionModel,load_tokenizer
 if not torch.cuda.is_available():raise RuntimeError('This inference recipe uses CUDA BF16')
 cfg=read(HERE/'model.json');base=args.base.resolve()
 if args.output.exists():raise FileExistsError('Choose a new output path')
 for p,d in cfg['sha'].items():assert sha(HERE/p)==d,p
 for r in read(HERE/'resources/qwen.json')['siblings']:
  if r['rfilename'].endswith('.safetensors'):assert sha(base/r['rfilename'])==r['lfs']['sha256']
 tok=load_tokenizer(str(base))
 m=DecisionModel(str(base),tok,'cuda',lora=16,dtype=torch.float32,head_dim=256)
 m.lm.config.use_cache=False
 w=load_file(str(HERE/'adapter/adapter_model.safetensors'))
 peft.set_peft_model_state_dict(m.lm,w)
 got=peft.get_peft_model_state_dict(m.lm)
 assert len(w)==372 and w.keys()==got.keys() and all(torch.equal(v,got[k].cpu())for k,v in w.items())
 head=torch.load(HERE/'adapter/head.pt',map_location='cpu',weights_only=True)
 assert cfg['revision']==head['base_revision']
 m.head.load_state_dict(head['head']);m.head.temperature=1.;m.eval()
 data=[json.loads(l)for l in args.input.read_text(encoding='utf-8-sig').splitlines()if l.strip()]
 assert len({x['key']for x in data})==len(data)>0
 seq=[]
 for x in data:
  if any(not isinstance(x[k],str)or not x[k].strip()for k in ['text','actor','g','p']):raise ValueError('Missing data')
  state=dict(passage=loc(x['text'],x['g'],x['actor']),actor=x['actor'],reference_activity=x['g'],candidate_activity=x['p'])
  request=SystemOneRequest(state=state,questions=dict(accept=dict(type='noul',instructions=cfg['instruction'])))
  rec,md=to_record(request)
  assert md[0]['keys']==['false','true']
  seq.append(m.encode(tok,rec,strict=True,max_state=1280,max_branch=1536))
 cuts=[0,len(seq)] if not args.split else [0,args.split,len(seq)]
 assert 0<=cuts[1]<=len(seq)
 batches=[]
 for start,end in zip(cuts,cuts[1:]):
  order=sorted(range(start,end),key=lambda j:len(seq[j]['ids']))
  batches.extend(order[i:i+12]for i in range(0,len(order),12))
 ans=[None]*len(seq)
 with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
  for ii in batches:
   z=torch.stack([a[0].float()for a in m.forward_batch([seq[j]for j in ii])])
   for j,s in zip(ii,(z[:,1]-z[:,0]).tolist()):
    assert math.isfinite(s)
    ans[j]=dict(key=data[j]['key'],score=s,threshold=cfg['threshold'],accept=bool(s>=cfg['threshold']),preset=cfg['preset'])
 with args.output.open('x',encoding='utf8')as f:
  for row in ans:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
 print('completed',len(ans),cfg['run'],cfg['epoch'])
if __name__=='__main__':
 cli=argparse.ArgumentParser(description=__doc__)
 cli.add_argument('--base',type=Path,default=HERE.parents[2]/'kev_pilot/resources/qwen')
 cli.add_argument('--split',type=int,default=0,help='start a new independently length-sorted block here')
 cli.add_argument('--input',type=Path,required=True);cli.add_argument('--output',type=Path,required=True)
 main(cli.parse_args())
