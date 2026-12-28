"""Describe reference edge misses under the existing matching rule without changing the score."""
from score import *
from collections import Counter
if __name__=='__main__':
 gold=rows(TEST/'test.jsonl')
 pred={r['id']:r for r in rows(HERE/'predictions.jsonl')}
 md={r['id']:r for r in rows(HERE/'scores/scores.jsonl')}
 ix={x['id']:x for x in csv.DictReader((TEST/'index.csv').open(encoding='utf-8-sig'))}
 records=[]
 for ex in gold:
  k=ex['id'];gc=ex['chains'];sc=md[k]
  valid=sc['json_valid'];pc=adj.strict_json(pred[k]['raw_output'])['chains'] if valid else []
  pm=adj.person_map(pc,gc,True)[0];inv={j:i for i,j in pm.items()}
  edges=adj.local_edges(pc,{i:('g',j) for i,j in pm.items()},Counter())[0]
  available=Counter({key:len(es) for key,es in edges.items()})
  count=0
  for j,chain in enumerate(gc):
   seq={n['sequence']:adj.norm(n['activity_name']) for n in chain['nodes']}
   pn=Counter(adj.norm(n['activity_name']) for n in pc[inv[j]]['nodes']) if j in inv else Counter()
   for ei,e in enumerate(chain['edges']):
    a,b=seq[e['from_sequence']],seq[e['to_sequence']]
    z=(('g',j),a,b)
    if not valid:why='invalid'
    elif not pc:why='valid_empty'
    elif j not in inv:why='unmatched_actor'
    elif not pn[a] and not pn[b]:why='neither_name'
    elif pn[a]<1 or pn[b]<1 or (a==b and pn[a]<2):why='one_name'
    elif available[z]:
     count+=1;available[z]-=1;why='match'
    else:why='both_names_no_edge'
    records.append(dict(id=k,genre=ix[k]['genre'],gold_chain=j,gold_edge=ei,person=chain['person']['person_name'],start=a,end=b,status=why))
  assert count==sc['metrics']['edge_only']['tp'],k
 assert len(records)==652
 save_csv(HERE/'scores/edge_diagnosis.csv',records)
 print(Counter(r['status'] for r in records))
 print('correct empty/exact',sum(x['exact_match'] for x in md.values()))
 print('pred tokens',sum(x['new_tokens'] for x in pred.values()),'wall',sum(dict((x['batch_seed'],x['batch_seconds']) for x in pred.values()).values()))

