"""Re-score *fixed* public extractions. The Y-only rows are diagnostic."""
from solo_common import *
gen=Path('../sft_cross_genre')
sys.path.insert(0,str(pilot.resolve()))
from replay import regression,alignment,instance_hits,revise,adj,prf
def main():
 regression();cx=Path('../cross_all')
 scores={x['id']:x for x in jl(cx/'scores/scores.jsonl')}
 indexes={x['id']:x for x in csvrows(cx/'scores/per_item.csv')}
 ref={x['id']:x['chains'] for p in [cx/'input/generalization/test.jsonl',cx/'input/supplemental/public_515.jsonl'] for x in jl(p)}
 pred={x['id']:x['raw_output']for p in [gen/'predictions.jsonl',cx/'pred_public.jsonl'] for x in jl(p)}
 assert len(ref)==len(pred)==715 and set(ref)==set(pred)<=set(scores)
 audit={x['key']:x for x in csvrows('details.csv') if x['split']!='test'}
 lookup=defaultdict(dict)
 for row in jl(v2/'external.jsonl')+jl(v2/'public_pairs.jsonl'):
  lookup[row['id']][tuple(row[t]for t in ['pi','gi','i','j'])]=audit[row['key']]
 assert len(audit)==sum(map(len,lookup.values()))==841
 methods=[m[:-7]for m in next(iter(audit.values())) if m.endswith('_accept')]
 sums=defaultdict(Counter);details=[]
 for k,gc in ref.items():
  s=scores[k];r=indexes[k];pc=adj.strict_json(pred[k])['chains'] if s['json_valid'] else []
  people,lit,other=alignment(pc,gc);m=s['metrics']
  assert set(other)==set(lookup[k]) and len(lit)==m['activity_name']['tp']
  for coord,(p,g)in other.items():
   a=lookup[k][coord]
   assert p.strip()==a['p'] and g.strip()==a['g']
  sets={'strict':set(),'reference_Y':{j for j,x in lookup[k].items()if x['vote']=='Y'}}
  for name in methods:
   accepted={j for j,x in lookup[k].items()if int(x[name+'_accept'])}
   sets[name]=accepted;sets[name+'_confirmed']=accepted&sets['reference_Y']
  for name,cs in sets.items():
   hit=instance_hits(pc,gc,people,lit|cs)
   for fmt in ['name_only','name_instance']:
    new=revise(m,len(cs),hit if fmt=='name_instance' else None)
    fields={b+'_tp':vals['tp']for b,vals in new.items()}
    for dim,group in [('overall','all'),('partition',r['partition']),('genre',r['genre'])]:
     for b,vals in new.items():
      sums[dim,group,name,fmt,b].update(n=1,added=len(cs),tp=vals['tp'],predicted=vals['predicted'],gold=vals['gold'])
    if fmt=='name_instance':details.append(dict(id=k,method=name,genre=r['genre'],partition=r['partition'],adds='|'.join(sorted(lookup[k][j]['key']for j in cs)),**fields))
 result=[]
 for (dim,group,name,fmt,b),c in sums.items():
  result.append(dict(dimension=dim,group=group,method=name,variant=fmt,metric=b,n=c["n"],added=c["added"],**prf(c['tp'],c['predicted'],c['gold'])))
  if dim=='overall' and b=='overall' and fmt=='name_instance':print(name,c['added'],round(result[-1]['f1']*100,3))
 base=next(x for x in result if x['dimension']=='overall'and x['method']=='strict' and x['variant']=='name_only' and x['metric']=='overall')
 assert (base['tp'],base['predicted'],base['gold'])==(3464,16459,17759)
 csvout('cross_replay.csv',result);csvout('cross_replay_rows.csv',details)
if __name__=='__main__':main()
