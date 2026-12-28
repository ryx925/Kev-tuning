from pathlib import Path
import json,sys,csv,hashlib,re,collections,random,os
from collections import Counter
home=Path(__file__).resolve().parent
os.chdir(home)
data=Path('data');data.mkdir(exist_ok=True)
ds=home.parents[1]/'RL-test/datasets/activity_chains_refined_20261217'
run=home.parent/'sft_refined_4b_B_2173ed7'
sys.path.insert(0,str(home.parents[1]/'RL-test/sft/code/src'))
from trip_chain.evaluation import adjacent as adj
from trip_chain.training.grpo_rewards import norm
def dump(p,l):p.write_text(''.join(json.dumps(z,ensure_ascii=False)+'\n' for z in l),encoding='utf8',newline=chr(10))
def rows(p):return [json.loads(l) for l in p.read_bytes().splitlines() if l.strip()]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
ix={r['id']:r for r in csv.DictReader((ds/'index.csv').open(encoding='utf-8-sig'))}
assert all(len({v['split'] for v in ix.values() if v[k]==x})==1 for k in ['text_sha256','split_group'] for x in set(v[k] for v in ix.values()))
def prepare():
 out=[];files={};tot=Counter()
 for sp in ['validation','test']:
  raw=run/f'evaluations/{sp}/epoch-3/temperature_0.7.jsonl'
  if sp=='test':assert sha(raw)==sha(home.parent/'sft_refined_4b_B_2173ed7/raw_test_epoch3/temperature_0.7.jsonl')
  db={r['id']:r for r in rows(ds/(sp+'.jsonl'))}
  files[sp]=sha(raw)
  rs=rows(raw);assert len(rs)==len(db)==len(set(r['id'] for r in rs))
  for x in rs:
   k=x['id'];gold=x['gold'];assert db[k]['chains']==gold['chains'] and ix[k]['split']==sp
   assert adj.compare_adjacent(x['raw_output'],gold)==x['scores']
   if not x['scores']['json_valid']:continue
   pc=json.loads(x['raw_output'])['chains'];gc=gold['chains']
   for pi,gi in adj.person_map(pc,gc,True)[0].items():
    pn=pc[pi]['nodes'];gn=gc[gi]['nodes']
    for i,(_,j) in adj.node_map(pn,gn).items():
     p=pn[i]['activity_name'].strip();g=gn[j]['activity_name'].strip()
     if norm(p)==norm(g):continue
     actor=gc[gi]['person']['person_name']
     out.append(dict(key=f'{k}/{pi}/{gi}/{i}/{j}',id=k,pi=pi,gi=gi,i=i,j=j,p=p,g=g,actor=actor,split=sp,source=ix[k]['source'],group=ix[k]['split_group'],book=ix[k]['book_id']))
     tot[sp,ix[k]['source']]+=1
 assert len(out)==len(set(r['key'] for r in out))
 rng=random.Random(851);rng.shuffle(out)
 for i,r in enumerate(out):r['no']=i+1
 dump(data/'real.jsonl',out)
 for p in [ds/(k+'.jsonl') for k in ['train','validation','test']]+[ds/'index.csv']:files[p.name]=sha(p)
 (data/'hashes.json').write_text(json.dumps(files,indent=2),encoding='utf8',newline=chr(10))
 print(tot,len(out),len({r['id']for r in out}))
 print('\n'.join(f"{r['no']} {r['actor']} | {r['g']} => {r['p']}" for r in out[:15]))
if __name__=='__main__':prepare()
