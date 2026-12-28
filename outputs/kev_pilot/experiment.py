"""Train published Kev LoRA + pointer or a DeBERTa baseline. No review labels are loaded."""
import os,sys,time,json,random,hashlib,math,subprocess
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
import torch,torch.nn.functional as F,peft,transformers
from resources.kev_model import DecisionModel,load_tokenizer
from resources.kev_api import SystemOneRequest,to_record
from safetensors.torch import load_file
from torch.optim import AdamW
cfg=json.loads(Path('plan.json').read_bytes())
mode=sys.argv[1];assert mode in ('kev','nocontext','deberta')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rows(p):return [json.loads(l) for l in Path(p).read_bytes().splitlines() if l]
def save(p,x):
 tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(x,indent=1));tmp.replace(p)
def temp():
 if float(subprocess.check_output(['nvidia-smi','--query-gpu=temperature.gpu','--format=csv,noheader,nounits']).strip())>=75:
  while float(subprocess.check_output(['nvidia-smi','--query-gpu=temperature.gpu','--format=csv,noheader,nounits']).strip())>70:time.sleep(6)
dev='cuda';seed=cfg['seed'];random.seed(seed);torch.manual_seed(seed)
batch=cfg['batch']
root=Path('runs')/mode;root.mkdir(exist_ok=True,parents=True)
tr=rows('data/kev_train.jsonl');ev=rows('data/eval_inputs.jsonl')
ys=[int(x['questions']['accept'].pop('label')) for x in tr]
req=tr+[x['request'] for x in ev]
assert all('label' not in x['questions']['accept'] for x in req)
meta=dict(seed=seed,batch=batch,lr=cfg['lr'],mode=mode,gpu=torch.cuda.get_device_name(),torch=torch.__version__,peft=peft.__version__,transformers=transformers.__version__,train=len(tr),eval=len(ev),input_hashes={p:sha(p) for p in ['plan.json','data/kev_train.jsonl','data/eval_inputs.jsonl','resources/kev_model.py','resources/kev_api.py']},steps=[],eval_stats=[])
def load_kev():
 base='resources/qwen';adapter=Path('resources/kev')
 for d in ['kev','qwen']:
  info=json.loads(Path('resources/'+d+'.json').read_bytes())
  meta[d]=[info['id'],info['sha']]
  for v in info['siblings']:
   if v['rfilename'].endswith(('.safetensors','.pt')):assert sha(Path('resources')/d/v['rfilename'])==v['lfs']['sha256']
 ck=torch.load(adapter/'head.pt',map_location='cpu',weights_only=True)
 assert ck['base_revision']==meta['qwen'][1]
 tok=load_tokenizer(base)
 m=DecisionModel(base,tok,dev,lora=16,dtype=torch.float32,head_dim=256)
 m.lm.config.use_cache=False
 m.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs=dict(use_reentrant=False))
 meta['checkpointing']=True
 w=load_file(str(adapter/'adapter_model.safetensors'))
 peft.set_peft_model_state_dict(m.lm,w)
 got=peft.get_peft_model_state_dict(m.lm)
 assert len(w)==372 and got.keys()==w.keys() and all(torch.equal(v,got[k].cpu()) for k,v in w.items())
 m.head.load_state_dict(ck['head'])
 m.head.temperature=ck['temperature'];meta['temperature_pretrained']=ck['temperature']
 xs=[]
 for r in req:
  if mode=='nocontext':r['state'].pop('passage')
  rec,md=to_record(SystemOneRequest(**r));assert md[0]['keys']==['false','true']
  enc=m.encode(tok,rec,strict=True,max_state=1024,max_branch=1280)
  xs.append(enc)
 meta['max_length']=max(len(x['ids']) for x in xs);meta['filtered']=0
 def forward(ii):
  scores=m.forward_batch([xs[i] for i in ii])
  return torch.stack([v[0].float() for v in scores])
 def persist(p):
  m.lm.save_pretrained(p,save_embedding_layers=False)
  torch.save({**{k:ck[k] for k in ('base','base_revision','lora','lora_placement','head_dim','option_isolation','special_embeddings','weights_dtype')},'temperature':1.,'head':m.head.state_dict()},p/'head.pt')
  tok.save_pretrained(p)
 return m,forward,persist,[len(x['ids']) for x in xs]
def load_deb():
 path=Path('../nli_activity_4b/weights/base')
 ver=json.loads(Path('../nli_activity_4b/base_verified.json').read_bytes())
 assert sha(path/'model.safetensors')==ver['sha256']['model.safetensors']
 meta['deberta']=[ver['repo'],ver['commit']]
 tok=transformers.AutoTokenizer.from_pretrained(path,local_files_only=True)
 m=transformers.AutoModelForSequenceClassification.from_pretrained(path,local_files_only=True).to(dev)
 assert m.config.id2label[0]=='entailment'
 def batchscore(pairs):
  features=tok([l for l,r in pairs],[r for l,r in pairs],padding=True,truncation=False,return_tensors='pt',verbose=False).to(dev)
  assert features.input_ids.shape[1]<=512
  return m(**features).logits.float()
 def makepair(r,raw):
  s=r['state'];left=s['reference_activity'] if raw else f"Passage: {s['passage']}\nActor: {s['actor']}\nReference activity: {s['reference_activity']}"
  return left,s['candidate_activity']
 pairs=[makepair(x,False) for x in req]
 lens=[len(tok(l,r).input_ids) for l,r in pairs]
 meta['max_length']=max(lens);assert max(lens)<=512
 meta['filtered']=0
 m.eval();ps=[];t=time.monotonic()
 with torch.inference_mode():
  for i in range(0,len(ev),32):
   z=batchscore([makepair(x['request'],True) for x in ev[i:i+32]])
   ps.extend(z.softmax(-1)[:,0].tolist())
 meta['nli_seconds']=time.monotonic()-t
 save(root/'nli.json',dict(zip([x['key'] for x in ev],ps,strict=True)))
 m.float();meta['finetune_precision']='fp32';meta['nli_precision']='fp16'
 def forward(ii):
  z=batchscore([pairs[i] for i in ii])
  return torch.stack([z[:,1:].logsumexp(-1),z[:,0]],1)
 def persist(p):
  m.save_pretrained(p);tok.save_pretrained(p)
 return m,forward,persist,lens
net,forward,persist,lens=load_deb() if mode=='deberta' else load_kev()
params=[p for p in net.parameters() if p.requires_grad]
meta['trainable']=sum(p.numel() for p in params)
print('loaded',meta,flush=True)
autocast=lambda:torch.autocast('cuda',dtype=torch.bfloat16,enabled=mode!='deberta')
@torch.inference_mode()
def evaluate(epoch):
 net.eval()
 torch.cuda.synchronize();t=time.monotonic();ps={}
 work=sorted(range(len(tr),len(req)),key=lens.__getitem__)
 with autocast():
  for i in range(0,len(work),12):
   if i%120==0:temp()
   ii=work[i:i+12]
   probs=forward(ii).float().softmax(-1)[:,1].tolist()
   for j,p in zip(ii,probs):
    assert math.isfinite(p)
    ps[ev[j-len(tr)]['key']]=p
 assert len(ps)==len(ev)
 secs=time.monotonic()-t
 meta['eval_stats'].append(dict(epoch=epoch,seconds=secs,rate=len(ps)/secs,peak_mib=torch.cuda.max_memory_allocated()/2**20))
 save(root/f'e{epoch}.json',ps);save(root/'log.json',meta)
 print(time.strftime('%H:%M:%S'),'eval',meta['eval_stats'][-1],flush=True)
if mode!='deberta':
 if mode=='kev':evaluate(0)
 net.head.temperature=1.
opt=AdamW(params,lr=cfg['lr'],weight_decay=.01)
for epoch in cfg['epochs']:
 net.train();ix=list(range(len(tr)));random.Random(seed+epoch).shuffle(ix)
 # form random buckets, sort locally by length to bound padding
 ix=[i for k in range(0,len(ix),64) for i in sorted(ix[k:k+64],key=lens.__getitem__)]
 losses=[];t=time.monotonic()
 for step,start in enumerate(range(0,len(ix),batch),1):
  if start%128==0:temp()
  ii=ix[start:start+batch];opt.zero_grad(set_to_none=True)
  with autocast():z=forward(ii)
  loss=F.cross_entropy(z.float(),torch.tensor([ys[i] for i in ii],device=dev))
  loss.backward()
  g=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
  opt.step();losses.append(loss.item())
  if step%16==0:print(time.strftime('%H:%M:%S'),epoch,step,round(sum(losses)/len(losses),4),'sec',round(time.monotonic()-t,1),flush=True)
 secs=time.monotonic()-t
 meta['steps'].append(dict(epoch=epoch,loss=sum(losses)/len(losses),seconds=secs,rate=len(tr)/secs,steps=len(losses),peak_mib=torch.cuda.max_memory_allocated()/2**20))
 p=root/f'epoch{epoch}';p.mkdir(exist_ok=True);persist(p)
 evaluate(epoch)
