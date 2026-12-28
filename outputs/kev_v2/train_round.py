"""Kev round 2. Full 8-sample updates contain four matched good/bad pairs."""
from prepare_round import *
import time,subprocess,math
sys.path.insert(0,str(pilot.resolve()))
from resources.kev_model import DecisionModel,load_tokenizer
from resources.kev_api import SystemOneRequest,to_record
import torch,peft,transformers
from torch.nn import functional as F
from safetensors.torch import load_file
def guard():
 def temp():return float(subprocess.check_output(['nvidia-smi','--query-gpu=temperature.gpu','--format=csv,noheader,nounits']).strip())
 if temp()>=75:
  while temp()>70:time.sleep(6)
def main():
 cfg=read('plan.json')['training'];seed=cfg['seed'];torch.manual_seed(seed);random.seed(seed)
 train=jl('v2_train.jsonl');ev=jl('v2_eval.jsonl')
 verify='--reload' in sys.argv
 root=Path('run');root.mkdir(exist_ok=True)
 mdir=pilot/'resources';base=mdir/'qwen'
 epoch=read('frozen_v2.json')['kev_v2']['epoch'] if verify else 0
 adapter=root/f'epoch{epoch}' if verify else mdir/'kev'
 for d in ['kev','qwen']:
  src=read(mdir/(d+'.json'))
  for v in src['siblings']:
   if v['rfilename'].endswith(('.safetensors','.pt')):assert sha(mdir/d/v['rfilename'])==v['lfs']['sha256']
 tok=load_tokenizer(str(base))
 m=DecisionModel(str(base),tok,'cuda',lora=16,dtype=torch.float32,head_dim=256)
 m.lm.config.use_cache=False
 m.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs=dict(use_reentrant=False))
 ck=torch.load(adapter/'head.pt',map_location='cpu',weights_only=True)
 assert ck['base_revision']==read(mdir/'qwen.json')['sha']
 w=load_file(str(adapter/'adapter_model.safetensors'))
 peft.set_peft_model_state_dict(m.lm,w)
 got=peft.get_peft_model_state_dict(m.lm)
 assert len(w)==372 and got.keys()==w.keys() and all(torch.equal(v,got[k].cpu()) for k,v in w.items())
 m.head.load_state_dict(ck['head']);m.head.temperature=1.
 ys=[int(r['questions']['accept'].pop('label'))for r in train]
 assert ys==[0,1]*(len(ys)//2)
 xs=[]
 for r in train+[q['request']for q in ev]:
  assert 'label' not in r['questions']['accept']
  rec,md=to_record(SystemOneRequest(**r));assert md[0]['keys']==['false','true']
  xs.append(m.encode(tok,rec,strict=True,max_state=1280,max_branch=1536))
 lens=[len(x['ids'])for x in xs]
 params=[p for p in m.parameters()if p.requires_grad]
 meta=dict(cfg=cfg,python=sys.version,torch=torch.__version__,peft=peft.__version__,transformers=transformers.__version__,gpu=torch.cuda.get_device_name(),train=len(train),filtered=0,evaluation=len(ev),max_len=max(lens),trainable=sum(p.numel() for p in params),sha256={str(p):sha(p) for p in ['plan.json','v2_train.jsonl','v2_eval.jsonl','train_round.py',adapter/'adapter_model.safetensors',adapter/'head.pt']},epochs=[])
 print('loaded',meta,flush=True)
 def forward(ii):
  with torch.autocast('cuda',dtype=torch.bfloat16):
   zz=m.forward_batch([xs[i] for i in ii])
   return torch.stack([v[0].float() for v in zz])
 @torch.inference_mode()
 def evaluate():
  m.eval();out={};t=time.monotonic()
  work=sorted(range(len(train),len(xs)),key=lens.__getitem__)
  for i in range(0,len(work),12):
   if i%120==0:guard()
   ii=work[i:i+12]
   z=forward(ii);delta=z[:,1]-z[:,0]
   for idx,v in zip(ii,delta.tolist()):out[ev[idx-len(train)]['key']]=v
  assert len(out)==len(ev) and all(math.isfinite(v)for v in out.values())
  return out,time.monotonic()-t
 if verify:
  v,dt=evaluate();saved=read(root/f'e{epoch}.json')
  diff=max(abs(v[k]-saved[k]) for k in v);print('reload',epoch,'rows',len(v),'max drift',diff)
  assert diff<1e-5
  dump(root/'reload.json',dict(epoch=epoch,n=len(v),max_drift=diff))
  return
 opt=torch.optim.AdamW(params,lr=cfg['lr'],weight_decay=.01)
 for e in range(1,cfg['epochs']+1):
  m.train();pairs=list(range(len(train)//2));rng=random.Random(seed+e);rng.shuffle(pairs)
  pairs=[i for j in range(0,len(pairs),48) for i in sorted(pairs[j:j+48],key=lambda t:max(lens[2*t:2*t+2]))]
  tic=time.monotonic();history=[]
  for start in range(0,len(pairs),4):
   if start%64==0:guard()
   ix=[v for j in pairs[start:start+4]for v in (2*j,2*j+1)]
   opt.zero_grad(set_to_none=True);z=forward(ix)
   bce=F.cross_entropy(z,torch.tensor([ys[j]for j in ix],device='cuda'),label_smoothing=cfg['label_smoothing'])
   diff=z[:,1]-z[:,0]
   loss=bce+cfg['ranking_weight']*F.softplus(cfg['margin']+diff[::2]-diff[1::2]).mean()
   loss.backward();torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
   opt.step();history.append([bce.item(),loss.item(),len(ix)])
   if len(history)%16==0:print(time.strftime('%H:%M:%S'),'epoch',e,'steps',len(history),'loss',round(loss.item(),4),'seconds',round(time.monotonic()-tic,1),flush=True)
  sec=time.monotonic()-tic
  ck_dir=root/f'epoch{e}';ck_dir.mkdir(exist_ok=True)
  m.lm.save_pretrained(ck_dir,save_embedding_layers=False);tok.save_pretrained(ck_dir)
  torch.save({**{k:ck[k] for k in ('base','base_revision','lora','lora_placement','head_dim','option_isolation','special_embeddings','weights_dtype')},'temperature':1.,'head':m.head.state_dict()},ck_dir/'head.pt')
  (ck_dir/'README.md').write_text(f'# Kev-0.8B 活动名称判定 · 第二次试验，第 {e} 轮\n\n包含 LoRA 和判别头。必须同时加载 Qwen3.5-0.8B-Base。分数为接受与拒绝的原始 logit 差，阈值见 frozen_v2.json。仅供离线研究。\n',encoding='utf8')
  scores,dt=evaluate();dump(root/f'e{e}.json',scores)
  row=dict(epoch=e,updates=len(history),train_sec=sec,eval_sec=dt,eval_rate=len(ev)/dt,peak_mib=torch.cuda.max_memory_allocated()/2**20,ce=sum(b*n for b,_,n in history)/len(train),loss=sum(b*n for _,b,n in history)/len(train))
  print(row,flush=True);meta['epochs'].append(row);dump(root/'log.json',meta)
if __name__=='__main__':main()
