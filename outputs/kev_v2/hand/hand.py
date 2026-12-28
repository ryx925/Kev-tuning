from pathlib import Path
import os, json, csv, sys, re, random
from collections import Counter,defaultdict
os.chdir(Path(__file__).resolve().parent)
ds=Path('../../../RL-test/datasets/activity_chains_refined_20261217')
train={x['id']:x for x in map(json.loads,(ds/'train.jsonl').read_text(encoding='utf-8-sig').splitlines())}
meta={x['id']:x['book_id'] for x in csv.DictReader((ds/'index.csv').open(encoding='utf-8-sig')) if x['id'] in train and x['split']=='train' and x['source']=='real'}
assert len(meta)==894
def norm(s):return ' '.join(s.split())
def rows():
 for id,book in meta.items():
  x=train[id];text=norm(x['text'])
  for ci,c in enumerate(x['chains']):
   for ni,n in enumerate(c['nodes']):
    g=n['activity_name'];a=c['person']['person_name']
    match=text.lower().find(norm(g).lower())
    if match==-1 or not a or not 4<=len(g.split())<=17:continue
    p=text[max(0,match-85):match+len(norm(g))+87]
    yield dict(id=id,ci=ci,ni=ni,actor=a,g=g,snippet=p)
if __name__=='__main__':
 print(Counter(meta.values()));print(Counter(meta[x['id']]for x in rows()))
