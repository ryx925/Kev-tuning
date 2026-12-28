from methods import *
from attributes import apply,total
e=read(here/'accepted.json')
records=[]
for method in ['strict','original','base','distil90','guard_mix_q','guard_mix_all','mix_context_balanced','reference']:
 for policy in (['auto']if method in ['strict','reference']else['auto','verified']):
  sel=defaultdict(list)
  for i in e[method]:
   if policy=='auto'or Y[i]:sel[P[i]['id']].append(P[i])
  changes={};res={}
  for k,row in C.items():
   if row['split']!='test':continue
   pc=apply(row,True)
   for x in sel[k]:pc[x['pi']]['nodes'][x['i']]['activity_name']=row['gc'][x['gi']]['nodes'][x['j']]['activity_name']
   st=row['st'];m=adj.compare_adjacent(json.dumps({'chains':pc}),{'chains':row['gc']})['metrics']if row['valid'] else st
   assert all(m[v][z]==st[v][z]for v in st for z in ('predicted','gold'))
   res[k]=m
  for source in ['real','generated','all']:
   metrics=total(m for k,m in res.items()if source=='all'or C[k]['source']==source)
   records.append(dict(method=method,policy=policy,source=source,**metrics))
csvout(here/'combined_fields.csv',records)
for v in records:
 if v['policy']=='auto':print(v['method'],v['source'],round(v['f1']*100,2))

