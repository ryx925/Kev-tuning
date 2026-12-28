from pathlib import Path
from collections import defaultdict,Counter
import os,sys,hashlib,json,csv,re,random
os.chdir(Path(__file__).resolve().parent)
pilot=Path('../kev_pilot')
ds=Path('../../RL-test/datasets/activity_chains_refined_20261217')
gen=Path('../sft_cross_genre')
def jl(p):return [json.loads(l)for l in Path(p).read_bytes().splitlines() if l]
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,r):Path(p).write_text(json.dumps(r,indent=1,ensure_ascii=False,allow_nan=False),encoding='utf8')
def write(p,rs):Path(p).write_bytes(''.join(json.dumps(x,ensure_ascii=False,allow_nan=False)+'\n' for x in rs).encode())
def csvrows(p):return list(csv.DictReader(Path(p).open(encoding='utf-8-sig')))
def csvout(p,rs):
 with Path(p).open('w',newline='',encoding='utf-8-sig')as f:
  w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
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
def pilotwin(text,g):
 w=text.split()
 focus=set(re.findall('[a-z0-9]+',g.lower()))-set('a an and in with for from at by of on that as his her the to their my it is me'.split())
 if len(w)<=115:return ' '.join(w)
 scores=[sum(1+min(9,len(t))/10 for t in re.findall('[a-z0-9]+',z.lower()) if t in focus) for z in w]
 i=max(range(len(w)),key=lambda j:sum(scores[j:j+16]))
 i=max(0,min(len(w)-115,i-49))
 return ' '.join(w[i:i+115])
ins=jl(pilot/'data/kev_train.jsonl')[0]['questions']['accept']['instructions']
def make(a,g,p,passage,label=None):
 q=dict(type='noul',instructions=ins)
 if label is not None:q['label']=bool(label)
 return dict(state=dict(passage=passage,actor=a,reference_activity=g,candidate_activity=p),questions={'accept':q})
def prepare():
 tr={x['id']:x for x in jl(ds/'train.jsonl')}
 txt={r['id']:r['text']for file in [ds/'validation.jsonl',ds/'test.jsonl',gen/'input/generalization/test.jsonl'] for r in jl(file)}
 assert not set(tr)&set(txt)
 new=jl('hand/events.jsonl');old=jl(pilot/'data/train_pairs.jsonl')
 grouped=defaultdict(list)
 for r in old:grouped[r['event']].append(r)
 audit=[];train=[];taken=set();omitted=Counter()
 def add(k,i,a,g,good,bad,kind,window,orig):
  assert len({clean(q).casefold() for q in [g,good,bad]})==3
  if k in taken:omitted['duplicate']+=1;return
  taken.add(k)
  for y,p in enumerate([bad,good]):
   audit.append(dict(event=k,id=i,actor=a,g=g,p=p,y=y,kind=kind,origin=orig))
   train.append(make(a,g,p,window,y))
 for r in new:
  i=r['id'];src=tr[i];c=src['chains'][r['ci']];g=c['nodes'][r['ni']]['activity_name'];a=c['person']['person_name']
  assert g==r['g'] and a==r['actor'] and clean(r['evidence'])in clean(src['text'])
  window=loc(src['text'],g,a)
  if clean(r['evidence'])not in window:omitted['evidence_absent']+=1;continue
  add(f"{i}/{r['ci']}/{r['ni']}",i,a,g,r['good'],r['bad'],r['kind'],window,'new')
 for k,(neg,pos)in grouped.items():
  i=pos['id'];g=pos['g'];a=pos['actor'];kind=pos['kind']
  assert pos['event']==neg['event'] and not neg['y'] and pos['y']
  if pos['source']=='constructed':
   if int(k[5:].split('_')[0])>=16:omitted['time_place_subsample']+=1;continue
   window=pos['passage']
  else:
   window=loc(tr[i]['text'],g,a)
   if kind in ('place','shorten'):
    place=pos['p'][len(g)+4:] if kind=='place' else g[len(pos['p'])+4:]
    if place.lower() not in window.lower():omitted['missing_place']+=1;continue
  add(k,i,a,g,pos['p'],neg['p'],kind,window,'reused')
 current=jl(pilot/'data/real.jsonl');ext=jl('external.jsonl')
 cache={r['key']:r['request']for r in jl(pilot/'data/eval_inputs.jsonl')}
 out=[];pilot_ext=[]
 pc={r['id']:r['raw_output']for r in jl(gen/'predictions.jsonl')}
 for x in current+ext:
  a=x['actor'];g=x['g'];p=x['p'];t=txt[x['id']]
  req=make(a,g,p,loc(t,g,a))
  copy=make(a,g,p,pilotwin(t,g))
  if x['split']=='external':
   s=json.loads(pc[x['id']])['chains'][x['pi']]['person']['person_name']
   pilot_ext.append(dict(key=x['key'],request=copy,q_actor=a if s==a else s+' / '+a))
  else:assert copy==cache[x['key']]
  out.append(dict(key=x['key'],request=req))
 assert not {(clean(x['g']).lower(),clean(x['p']).lower())for x in audit}&{(clean(x['g']).lower(),clean(x['p']).lower())for x in current+ext}
 assert len(out)==593 and len(set(x['key'] for x in out))==593
 write('v2_train.jsonl',train);write('v2_sources.jsonl',audit);write('v2_eval.jsonl',out);write('pilot_ext.jsonl',pilot_ext)
 report=dict(events=len(taken),n=len(train),mix=Counter(r['origin'] for r in audit),types=Counter(r['kind']for r in audit),omitted_events=omitted,window_words=196,held=Counter(r['split'] for r in current+ext),hash={str(p):sha(p) for p in ['hand/events.jsonl','v2_train.jsonl','v2_eval.jsonl','pilot_ext.jsonl','plan.json',gen/'predictions.jsonl']})
 dump('data_audit.json',report);print(report)
if __name__=='__main__':prepare()
