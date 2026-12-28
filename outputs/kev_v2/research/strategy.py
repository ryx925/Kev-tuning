"""Frozen ordinal scores. Pure Python; neither test labels nor model inference are used.
Run: python strategy.py --input forward.jsonl --output scored.jsonl
Input rows: {"key":"...", "kev1":0.83, "qwen_ab":0.84, "qwen_ba":0.9, "nli":0.4}
nli is optional; all scores must be unrounded numbers. The fused score is NOT a probability.
"""
import argparse,json,math
from pathlib import Path
from functools import lru_cache
HERE=Path(__file__).resolve().parent

@lru_cache(None)
def locked():
 return json.loads((HERE/'frozen.json').read_bytes())

def qwen_message(a,b,actor):
 prompt=locked()['qwen_meta']['prompt']
 return [{'role':'user','content':prompt+f"Actor: {actor}\nA: {a}\nB: {b}\nEquivalent?"}]

def logp(p):
 if not math.isfinite(p) or p<0. or p>1.: raise ValueError(f'Invalid probability {p!r}')
 def clip(x):return max(1e-7,min(1.-1e-7,x))
 return math.log(clip(p)/clip(1.-p))

def raw_scores(kev1,qwen_ab,qwen_ba,nli=None):
 k,a,b=map(float,(kev1,qwen_ab,qwen_ba))
 q=(logp(a)+logp(b))/2
 out=dict(kev1=k,qwen_pair=q,fusion=logp(k)+q/3)
 if nli is not None:
  nli=float(nli);logp(nli);out['nli']=nli
 return out

def score_one(kev1,qwen_ab,qwen_ba,nli=None):
 out={}
 for m,v in raw_scores(kev1,qwen_ab,qwen_ba,nli).items():
  out[m+'_score']=v;out[m+'_accept']=int(v>=locked()['thresholds'][m])
 return out

def apply(inp,out):
 if inp.resolve()==out.resolve():raise ValueError('Choose separate input and output files')
 seen=set();rows=[]
 with inp.open(encoding='utf-8-sig') as src:
  for line in src:
   if not line.strip():continue
   r=json.loads(line)
   if r['key'] in seen:raise ValueError(f"Repeated key {r['key']}")
   seen.add(r['key'])
   rows.append(dict(key=r['key'],**score_one(r['kev1'],r['qwen_ab'],r['qwen_ba'],r.get('nli'))))
 out.write_text(''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n'for r in rows),encoding='utf8')

if __name__=='__main__':
 cli=argparse.ArgumentParser(description=__doc__)
 cli.add_argument('--input',required=True,type=Path)
 cli.add_argument('--output',required=True,type=Path)
 args=cli.parse_args();apply(args.input,args.output)

