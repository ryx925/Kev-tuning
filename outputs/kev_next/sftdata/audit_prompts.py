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
print('input token stats',min(len(y)for _,y in jobs),max(len(y)for _,y in jobs),sum(len(y)for _,y in jobs)/len(jobs))

