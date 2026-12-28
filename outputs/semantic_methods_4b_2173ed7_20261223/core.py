from pathlib import Path
from collections import Counter,defaultdict
from copy import deepcopy
import os,sys,json,hashlib,csv,itertools,random,math,time,statistics,re
here=Path(__file__).resolve().parent
orig=here.parent/'semantic_sft_2173ed7_20261219'
root=Path('/home/administrator/projects/RL-test')
run=root/'sft/run_refined_4b_B_2173ed7'
sys.path.insert(0,str(run/'source_snapshot/src'))
from trip_chain.evaluation import adjacent as adj
from trip_chain.training.grpo_rewards import norm,assignment
from trip_chain.data.grpo import strict_json
from trip_chain.evaluation.chain_f1 import prf
def read(f):return json.loads(f.read_bytes())
def rows(f):return [json.loads(x)for x in f.read_bytes().splitlines()if x.strip()]
def sha(f):
 with f.open('rb')as p:return hashlib.file_digest(p,'sha256').hexdigest()
def dump(f,v):f.write_text(json.dumps(v,ensure_ascii=False,indent=1))
def csvout(f,rr):
 with f.open('w',encoding='utf-8-sig',newline='')as stream:
  wr=csv.DictWriter(stream,fieldnames=list(rr[0]));wr.writeheader();wr.writerows(rr)
def nav(split):return run/f'evaluations/{split}/epoch-3/temperature_0.7.jsonl'
def xyz(node):return node['activity_name'].strip()
def prepare():
 ix={v['id']:v for v in csv.DictReader((run/'dataset/index.csv').open(encoding='utf-8-sig'))}
 spans=[];cases=[];pairs=[];groups=[];ref={}
 for split,N in [('validation',249),('test',261)]:
  db={x['id']:x for x in rows(run/f'dataset/{split}_annotations.jsonl')}
  assert len(db)==N
  if split=='test':
   assert sha(nav(split))==sha(here.parent/'sft_refined_4b_B_2173ed7/raw_test_epoch3/temperature_0.7.jsonl')==read(orig/'nli/model_run.json')['sft_sha256']
  rs=rows(nav(split));assert len(rs)==N
  for x in rs:
   k=x['id']
   assert ix[k]['split']==split and k not in ref and x['gold']['chains']==db[k]['chains']
   ref[k]=db[k]['text']
   st=adj.compare_adjacent(x['raw_output'],x['gold']);assert st==x['scores']
   pc=strict_json(x['raw_output'])['chains']if st['json_valid']else []
   gc=x['gold']['chains'];m=adj.person_map(pc,gc,True)[0]
   src=ix[k]['source'];cases.append(dict(id=k,split=split,source=src,book=ix[k]['book_id'],valid=st['json_valid'],pc=pc,gc=gc,st=st['metrics']))
   hit=0
   for pi,gi in m.items():
    pn=pc[pi]['nodes'];gn=gc[gi]['nodes']
    lit={i:j for i,(_,j) in adj.node_map(pn,gn).items() if norm(xyz(pn[i]))==norm(xyz(gn[j]))}
    hit+=len(lit)
    aa=[i for i in range(len(pn))if i not in lit];bb=[j for j in range(len(gn))if j not in lit.values()]
    if not aa or not bb:continue
    left=pc[pi]['person']['person_name'];right=gc[gi]['person']['person_name']
    actor=left if left==right else left+' / '+right
    grid=[]
    for i in aa:
     row=[]
     for j in bb:
      q=dict(id=k,source=src,split=split,pi=pi,gi=gi,i=i,j=j,p=xyz(pn[i]),g=xyz(gn[j]),actor=actor)
      row.append(len(pairs));pairs.append(q)
     grid.append(row)
    groups.append(dict(id=k,source=src,split=split,pi=pi,gi=gi,actor=actor,aa=aa,bb=bb,lit=lit,grid=grid))
   assert hit==st['metrics']['activity_name']['tp']
 print('cases',len(cases),'groups',len(groups),'pairs',len(pairs),Counter((x['split'],x['source'])for x in pairs))
 for spl in ['validation','test']:
  gg=[q for q in groups if q['split']==spl]
  print(spl,len(gg),sum(len(q['aa'])for q in gg),sum(len(q['bb'])for q in gg),max([len(q['aa'])*len(q['bb'])for q in gg]))
 dump(here/'cases.json',cases);dump(here/'pairs.json',pairs);dump(here/'groups.json',groups)
 rr=here/'blind';rr.mkdir(exist_ok=True)
 rng=random.Random(43);ids=list(range(len(groups)));rng.shuffle(ids)
 mapping=[];lines=[];passages={}
 for t,u in enumerate(ids,1):
  q=groups[u];fl=rng.randrange(2);mapping.append([u,fl])
  aa=[pairs[l[0]]['p']for l in q['grid']];bb=[pairs[i]['g']for i in q['grid'][0]]
  def join(a):return ' | '.join(f"{i} "+' '.join(v.split()) for i,v in enumerate(a,1))
  if fl:aa,bb=bb,aa
  lines.append(f"{t} {q['actor']}  A: {join(aa)}  B: {join(bb)}")
  passages[t]=ref[q['id']]
 dump(here/'mapping.json',mapping);dump(rr/'passages.json',passages)
 (rr/'groups.txt').write_text('\n'.join(' '.join(s.split()) for s in lines)+'\n')
 print('lines',len(lines),sum(map(len,lines)),max(map(len,lines)))
if __name__=='__main__':prepare()

