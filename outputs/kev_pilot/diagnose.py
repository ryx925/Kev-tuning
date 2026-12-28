"""After the primary evaluation: upstream mapping coverage and threshold fragility."""
from analyse import *
from collections import Counter
d=Path('../semantic_methods_4b_2173ed7_20261223')
pairs=read(d/'pairs.json')
old=read(d/'judgments.json')
assert hashlib.sha256((d/'pairs.json').read_bytes()).hexdigest()==old['sha']
current={x['key']:x for x in review() if x['split']=='test'}
original=rows('../sft_refined_4b_B_2173ed7/raw_test_epoch3/temperature_0.7.jsonl')
db={r['id']:(json.loads(r['raw_output'])['chains'],r['gold']['chains']) for r in original if r['scores']['json_valid']}
res=[]
for r,v in zip(pairs,old['votes'],strict=True):
 if r['split']!='test':continue
 key='/'.join(str(r[k]) for k in ('id','pi','gi','i','j'))
 pc,gc=db[r['id']]
 assert r['p']==pc[r['pi']]['nodes'][r['i']]['activity_name'].strip()
 assert r['g']==gc[r['gi']]['nodes'][r['j']]['activity_name'].strip()
 res.append(dict(key=key,source=r['source'],actor=r['actor'],p=r['p'],g=r['g'],historical_votes=v,in_node_map=int(key in current),new_vote=current.get(key,{}).get('vote','')))
assert len({r['key'] for r in res})==len(res)
assert sum(r['in_node_map'] for r in res)==len(current)
save('alignment_probe.csv',res)
print('Historical proxy',Counter((r['historical_votes'],r['in_node_map']) for r in res))
print('All three',Counter(r['new_vote'] for r in res if r['historical_votes']==3))
s=read('locked.json')['kev'];p=read(f"runs/kev/e{s['epoch']}.json")
rr=[]
for sp in ['validation','test']:
 ds=[r for r in review() if r['split']==sp and r['y']!=None]
 for t in [0.999999,s['threshold'],1.]:
  rr.append(dict(split=sp,threshold=t,**metrics(ds,p,t)))
save('rounding_diagnostic.csv',rr)
per=list(csv.DictReader(Path('per_candidate.csv').open(encoding='utf-8-sig')))
test=[r for r in per if r['split']=='test']
save('review_priority.csv',[r for r in test if (r['vote']!='Y' and r['kev_accept']=='1') or (r['vote']=='Y' and r['kev_accept']=='0')])
swap=Counter((r['vote'],int(r['nli_accept']),int(r['kev_accept'])) for r in test)
save('paired_changes.csv',[dict(vote=k[0],nli=k[1],kev=k[2],n=n) for k,n in sorted(swap.items())])
