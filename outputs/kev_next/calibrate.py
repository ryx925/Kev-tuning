"""Exploratory calibration after E8, without any change to E0 / E3_10 weights.
Pool 35 validation negatives with 73 unique held-out SFT negatives (not used to train these two models).
Use the ceil(0.90*(108+1))th sorted score as a strict lower boundary (reject all ties).
Do not lower the dev-only main threshold. No other settings or sweeps.
SFT data come from train, can have different difficulty, not a coverage guarantee.
"""
from engine import *
root=Path('calibration')
def main():
 root.mkdir(exist_ok=True);fixed=read('locked.json')['main'];sc={}
 rows=csvrows(data/'consensus.csv')
 assert not read('runs/E3_10/train.json')['real_draws'] and fixed['choice']=='E3_10'
 assert all(v['split']=='train'for v in rows)
 assert len(rows)==245 and read(previous/'hard/log.json')['sha256']['expanded.jsonl']==sha(source)
 for n,where in [('E0',Path(plan['E0'])),('E3_10',Path('export/main/adapter'))]:
  e=Engine(where);_,s,_=e.cache(realrows(),n)
  dump(root/f'{n}.json',s.tolist())
  values=[v for r,v in zip(rows,s.tolist())if r['vote']=='N'and r['status']=='ok']
  assert len(values)==73
  dev=read(previous/'hard/e1.json') if n=='E0' else read('runs/E3_10/dev48.json')
  neg=values+[dev[r['key']]for r in validation()if r['vote']=='N']
  assert len(neg)==108
  rank=math.ceil(.90*(len(neg)+1))
  t=max(math.nextafter(sorted(neg)[rank-1],math.inf),fixed['records'][n]['threshold'])
  sc[n]=dict(cut=t,rank=rank,sft_fp=sum(x>=t for x in values),dev=metrics(validation(),dev,t))
  print(n,sc[n]);del e
  torch.cuda.empty_cache()
 dump(root/'cut.json',sc)
 dump(root/'manifest.json',{str(p):sha(p)for p in [root/'cut.json',root/'E0.json',root/'E3_10.json','calibrate.py','locked.json','sftdata/consensus.csv']})
if __name__=='__main__':main()
