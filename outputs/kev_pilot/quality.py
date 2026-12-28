from review import *
from collections import defaultdict
from pathlib import Path
import hashlib
s=rows('data/train_pairs.jsonl');hold=rows('data/challenge.jsonl')
def group(ds):
 m=defaultdict(list)
 for r in ds:m[r['event']].append(r)
 assert all(len(q)==2 and {x['y'] for x in q}=={0,1} and len(set(x['passage'] for x in q))==1 for q in m.values())
 return m
a=group(s);b=group(hold)
assert len(a)==256 and len(b)==48
assert not set(r['id'] for r in s)&set(r['id'] for r in review()+hold)
assert not set(r['group'] for r in s)&set(r['group'] for r in review()+hold)
txt={x['id']:' '.join(x['text'].split()).lower() for x in rows('../../RL-test/datasets/activity_chains_refined_20261217/train.jsonl')}
audit=[]
for recs in a.values():
 r=next(x for x in recs if x['y']==1)
 if r['kind'] not in ('place','shorten'):continue
 place=(r['p'][len(r['g'])+4:] if r['kind']=='place' else r['g'][len(r['p'])+4:])
 assert place.lower() in txt[r['id']]
 audit.append(dict(event=r['event'],kind=r['kind'],place=place,full_source_mention=1,window_mention=int(place.lower() in r['passage'].lower()),passage=r['passage']))
save('data/place_window_check.csv',audit)
print(Counter((r['kind'],r['window_mention']) for r in audit))
for rows_ in [hold,[x for x in s if x['source']=='constructed']]:
 assert all({r['y'] for r in rows_ if (r['actor'],r['g'],r['p'])==(x['actor'],x['g'],x['p'])}=={0,1} for x in rows_)
print('Labels, split groups and hold-out counterfactuals OK')
print('Cross partition identical actor, reference, candidate triples in real SFT:')
A=[x for x in review() if x['split']=='validation'];B=[x for x in review() if x['split']=='test']
def names(xs):return {tuple(' '.join(x[k].lower().split()) for k in ['actor','g','p']) for x in xs}
print(len(names(A)&names(B)))
