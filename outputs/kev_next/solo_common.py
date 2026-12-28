from pathlib import Path
import os,sys,hashlib,json,csv,re,random
from collections import Counter,defaultdict
os.chdir(Path(__file__).resolve().parent)
pilot=Path('../kev_pilot')
v2=Path('../kev_v2')
ds=Path('../../RL-test/datasets/activity_chains_refined_20261217')
def jl(p):return [json.loads(l)for l in Path(p).read_bytes().splitlines() if l]
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,r):Path(p).write_bytes(json.dumps(r,indent=1,ensure_ascii=False,allow_nan=False).encode())
def write(p,rs):Path(p).write_bytes(''.join(json.dumps(x,ensure_ascii=False,allow_nan=False)+'\n' for x in rs).encode())
def csvrows(p):return list(csv.DictReader(Path(p).open(encoding='utf-8-sig')))
def csvout(p,rs):
 with Path(p).open('w',newline='',encoding='utf-8-sig')as f:
  w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
if __name__=='__main__':
 val={x['key']for x in jl(pilot/'data/real.jsonl')if x['split']=='validation'}
 ev=jl(v2/'v2_eval.jsonl')
 dev=[x for x in ev if x['key'] in val]
 test=[x for x in ev if x['key'] not in val]+jl(v2/'public_new.jsonl')
 assert len(val)==len(dev)==211 and len(test)==1054
 for r in dev+test:
  assert set(r)=={'request','key'} and set(r['request']['state'])=={'actor','reference_activity','candidate_activity','passage'}
  assert 'label' not in r['request']['questions']['accept']
 write('dev.jsonl',dev);write('test_inputs.jsonl',test)
 dump('initial_hashes.json',{str(p):sha(p)for p in ['dev.jsonl','test_inputs.jsonl',v2/'v2_train.jsonl',v2/'run/e1.json',v2/'run/e2.json',v2/'pub_e1.json',v2/'pub_e2.json',v2/'public_a.csv',v2/'public_b.csv',v2/'vote_a.csv',v2/'vote_b.csv',pilot/'per_candidate.csv']})

