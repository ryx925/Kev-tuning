"""Apply the frozen rules to unrounded model scores, without loading models."""
from pathlib import Path
import csv,json,argparse,math
from research.strategy import logp
K=Path(__file__).resolve().parent
locked=json.loads((K/'frozen_v2.json').read_bytes())
def apply(x):
 k=float(x['kev1']);a,b=float(x['qwen_ab']),float(x['qwen_ba'])
 q=(logp(a)+logp(b))/2;v=logp(k)
 def w(m):
  r=float(x[f"e{locked[m]['epoch']}"])
  if not math.isfinite(r):raise ValueError('Nonfinite logit')
  return r
 values=dict(kev1=k,kev_v2=w('kev_v2'),qwen_pair=q,fusion=v+q/3,
  v2_pair=w('v2_pair')+q/3,blend=(w('blend')+v/3+q)/3)
 out={'key':x['key'],**{m:int(s>=locked[m]['threshold'])for m,s in values.items()}}
 for m,name in [('kev1','guard'),('kev_v2','guard_v2')]:
  out[name]=int(out[m] and min(a,b)>=.5)
 out['guard_tight']=int(w('kev_v2_strict')>=locked['kev_v2_strict']['threshold'] and min(a,b)>=.5)
 out['guard_qwen']=int(min(a,b)>=.5)
 return out
def score_all(read_path,write_path):
 if read_path.resolve()==write_path.resolve():raise ValueError('Keep input and output separate')
 seen=set();rows=[]
 for line in read_path.read_text(encoding='utf-8-sig').splitlines():
  if not line.strip():continue
  x=json.loads(line)
  if x['key'] in seen:raise ValueError('Duplicate key')
  rows.append(apply(x));seen.add(x['key'])
 if not rows:raise ValueError('No data')
 with write_path.open('x',encoding='utf8')as f:
  for item in rows:f.write(json.dumps(item,ensure_ascii=False)+'\n')
def verify():
 rows=list(csv.DictReader((K/'details.csv').open(encoding='utf-8-sig')))
 by_key={r['key']:r for r in rows if r['split']!='test'}
 for prefix in ['ext','pub']:
  k,q,e1,e2=[json.loads((K/(f'{prefix}_{tag}.json' if prefix=='pub' or tag in ['kev','qwen'] else f'run/{tag}.json')).read_bytes())for tag in ['kev','qwen','e1','e2']]
  for t,v in k.items():
   ans=apply(dict(key=t,kev1=v,qwen_ab=q[t][0],qwen_ba=q[t][1],e1=e1[t],e2=e2[t]))
   row=by_key.pop(t)
   for m,y in ans.items():
    if m!='key':assert int(row[m+'_accept'])==y,(t,m)
 assert not by_key
 print('Verified ten rules on all 841 public pairs.')
if __name__=='__main__':
 cli=argparse.ArgumentParser(description=__doc__)
 cli.add_argument('--verify',action='store_true')
 cli.add_argument('--input',type=Path)
 cli.add_argument('--output',type=Path)
 args=cli.parse_args()
 if args.verify:verify()
 elif args.input and args.output:score_all(args.input,args.output)
 else:cli.error('Pass --verify, or --input and --output')
