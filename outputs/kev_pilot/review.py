from pathlib import Path
import json,os,csv
from collections import Counter
os.chdir(Path(__file__).resolve().parent)
def rows(name):return [json.loads(l) for l in Path(name).read_bytes().splitlines() if l]
def save(name,rr):
 with Path(name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,list(rr[0]));w.writeheader();w.writerows(rr)
def review():
 a={};b={}
 for ln in Path('data/rater_a.txt').read_text(encoding='utf-8-sig').splitlines():
  if ln.strip():
   i,r=ln.split();assert int(i) not in a;a[int(i)]=r
 for ln in Path('data/rater_b.txt').read_text(encoding='utf-8-sig').splitlines():
  if ln.strip():
   r,*ids=ln.split()
   for i in ids:assert int(i) not in b;b[int(i)]=r
 assert set(a)==set(b)==set(range(1,425))
 rs=rows('data/real.jsonl')
 for x in rs:
  n=x['no'];x['a']=a[n];x['b']=b[n];x['vote']=a[n] if a[n]==b[n] else 'D'
  x['y']={'Y':1,'N':0}.get(x['vote'])
 return rs
if __name__=='__main__':
 rs=review();print(Counter((r['split'],r['vote']) for r in rs))
 print(Counter(r['a']+r['b'] for r in rs))
 print(Counter((r['split'],r['source'],r['vote']) for r in rs))
 save('data/review.csv',rs)
