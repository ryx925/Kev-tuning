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
part='train'
ip=Path('inputs.jsonl');n=180
sp=run/'system_prompt.txt';up=run/'user_prompt.txt'
assert sha256(sp)==c['system_prompt_sha256'] and sha256(up)==c['user_prompt_sha256']
assert sha256(Path('../../../RL-test/datasets/activity_chains_refined_20261217/train.jsonl'))==c['dataset_sha256']
system=sp.read_text().strip()
user=up.read_text()
data=readl(ip)
assert len(data)==len(set(x['id'] for x in data))==n and all(set(x)=={'text','id'} for x in data)
jobs=[(x['id'],prompt_ids(tok,system,x['text'],user)) for x in data]
assert all(len(t[1])<1750 for t in jobs)
bs=12
cfg=dict(revision='run_refined_4b_B_2173ed7',model=c['model'],checkpoint=str(a),adapter_sha256=sha256(a/'adapter_model.safetensors'),system_sha256=sha256(sp),user_sha256=sha256(up),inputs_sha256=sha256(ip),batch=bs,seed='42 + resumed record count; slots from continuous_train.py',temperature=.7,top_p=1.,top_k=0,limit=4608,thinking=False,merged_in_memory=True,dtype='bf16',torch=torch.__version__,transformers=transformers.__version__,peft=peft.__version__,device=torch.cuda.get_device_name(),order=[k for k,v in jobs])
cp=Path(f'config_{part}.json')
if cp.exists():assert read(cp)==cfg
else:cp.write_text(json.dumps(cfg,indent=2))
path=Path('pred.jsonl')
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

