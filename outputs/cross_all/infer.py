"""Batched offline forward inference: input ID + passage only, no test labels."""
from pathlib import Path
import os,sys,hashlib,json,time,gc,subprocess
os.chdir(Path(__file__).resolve().parent)
run=Path.home()/'projects/RL-test/sft/run_refined_4b_B_2173ed7'
sys.path.insert(0,str(run/'source_snapshot'))
from evaluate_sft_epoch_checkpoint import prompt_ids,stop_ids,sha256
import torch,transformers,peft
def read(p):return json.loads(p.read_bytes())
def readl(p):return [json.loads(s) for s in p.read_bytes().splitlines()]
c=read(run/'evaluations/test/epoch-3/config.json')
best=read(run/'best_checkpoint.json')
a=run/best['checkpoint']
assert best['epoch']==3 and sha256(a/'adapter_model.safetensors')==best['adapter_sha256']==c['adapter_sha256']
assert sha256(a/'adapter_config.json')==c['adapter_config_sha256']
tok=transformers.AutoTokenizer.from_pretrained(c['model'],local_files_only=True)
part=sys.argv[1];assert part in ('public','restricted')
ip=Path(f'inputs_{part}.jsonl')
n=515 if part=='public' else 335
sp=Path('input/system_prompt.txt')
up=run/'user_prompt.txt'
assert sha256(up)==c['user_prompt_sha256']
files={n:h for h,n in (l.split() for l in Path('input/SHA256SUMS').read_text().splitlines())}
for p in [sp]:assert sha256(p)==files[str(p.relative_to('input'))]
system=sp.read_text().strip()
user=up.read_text()
data=readl(ip)
assert len(data)==len(set(x['id'] for x in data))==n and all(set(x)=={'text','id'} for x in data)
jobs=[(x['id'],prompt_ids(tok,system,x['text'],user)) for x in data]
jobs.sort(key=lambda t:len(t[1]))
bs=16
cfg=dict(revision='57daf5f7a538599cdcc27616a26db58494deaf40',model=c['model'],checkpoint=str(a),adapter_sha256=sha256(a/'adapter_model.safetensors'),system_sha256=sha256(sp),user_sha256=sha256(up),inputs_sha256=sha256(ip),batch=bs,seed='42 + start index in ascending prompt length; split batches on OOM',temperature=.7,top_p=1.,top_k=0,limit=4608,thinking=False,merged_in_memory=True,dtype='bf16',torch=torch.__version__,transformers=transformers.__version__,peft=peft.__version__,device=torch.cuda.get_device_name(),order=[k for k,v in jobs])
cp=Path(f'config_{part}.json')
if cp.exists():assert read(cp)==cfg
else:cp.write_text(json.dumps(cfg,indent=2))
path=Path(f'pred_{part}.jsonl')
done={x['id'] for x in readl(path)} if path.exists() else set()
print('ready, lengths',len(jobs[0][1]),len(jobs[-1][1]),'previous',len(done),flush=True)
model=transformers.AutoModelForCausalLM.from_pretrained(c['model'],local_files_only=True,dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa')
model=peft.PeftModel.from_pretrained(model,a,is_trainable=False).merge_and_unload().eval()
gc.collect();torch.cuda.empty_cache()
stops=stop_ids(model,tok)
print('stop ids',stops)
def thermal():
 t=float(subprocess.check_output(['nvidia-smi','--query-gpu=temperature.gpu','--format=csv,noheader,nounits']).strip())
 if t>=75:
  while t>70:
   time.sleep(8)
   t=float(subprocess.check_output(['nvidia-smi','--query-gpu=temperature.gpu','--format=csv,noheader,nounits']).strip())
@torch.inference_mode()
def infer(work,seed):
 torch.manual_seed(seed)
 t=time.monotonic()
 m=max(len(v) for _,v in work)
 x=torch.tensor([[tok.pad_token_id]*(m-len(v))+v for _,v in work],device='cuda')
 mask=torch.tensor([[0]*(m-len(v))+[1]*len(v) for _,v in work],device='cuda')
 pos=(mask.cumsum(1)-1).clamp(min=0)
 cache=None; active=list(range(len(work)));tokens=[[] for _ in work]
 for step in range(cfg['limit']):
  if step%256==0:thermal()
  out=model(input_ids=x,attention_mask=mask,position_ids=pos,past_key_values=cache,use_cache=True,logits_to_keep=1)
  cache=out.past_key_values
  p=(out.logits[:,-1,:].float()/cfg['temperature']).softmax(-1)
  x=(p/torch.empty_like(p).exponential_()).argmax(-1,keepdim=True)
  del out,p
  kept=[]
  for i,z in enumerate(x.flatten().tolist()):
   tokens[active[i]].append(z)
   if z not in stops:kept.append(i)
  if not kept:break
  pos=pos[:,-1:]+1
  if len(kept)<len(active):
   idx=torch.tensor(kept,device='cuda')
   cache.batch_select_indices(idx)
   x=x[idx];mask=mask[idx];pos=pos[idx]
   active=[active[i] for i in kept]
  mask=torch.cat([mask,torch.ones_like(x)],dim=-1)
  if step%400==399:print('step',step+1,'active',len(active),'sec',round(time.monotonic()-t,1),flush=True)
 dur=time.monotonic()-t
 return [dict(id=k,raw_output=tok.decode(ts,skip_special_tokens=True),new_tokens=len(ts),hit_token_limit=ts[-1] not in stops,prompt_tokens=len(ids),batch_seconds=dur,batch_size=len(work),batch_seed=seed) for (k,ids),ts in zip(work,tokens)]
def process(start,work):
 if all(k in done for k,_ in work):return
 try:result=infer(work,42+start)
 except RuntimeError as error:
  if 'out of memory' not in str(error).lower():raise
  if len(work)==1:raise
  result=None
 if result is None:
  gc.collect();torch.cuda.empty_cache()
  k=len(work)//2
  print('split batch',len(work))
  process(start,work[:k]);process(start+k,work[k:]);return
 fresh=[r for r in result if r['id'] not in done]
 tmp=path.with_suffix('.tmp')
 tmp.write_bytes((path.read_bytes() if path.exists() else b'')+''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in fresh).encode())
 tmp.replace(path)
 done.update(x['id'] for x in fresh)
 print(time.strftime('%H:%M:%S'),'completed',len(done),'peak GiB',round(torch.cuda.max_memory_allocated()/2**30,2),'seconds',round(result[0]['batch_seconds'],1),'lengths',[x['new_tokens'] for x in fresh],flush=True)
if __name__=='__main__':
 for start in range(0,n,bs):
  if all(k in done for k,_ in jobs[start:start+bs]):continue
  process(start,jobs[start:start+bs])
  if Path('pause_after_batch').exists():break
 print('done',len(done))
