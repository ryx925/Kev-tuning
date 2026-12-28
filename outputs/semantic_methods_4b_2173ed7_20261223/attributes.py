from core import *
import unicodedata
C={r['id']:r for r in read(here/'cases.json')if r['split']=='test'}
def clean(s,f):
 s=norm(unicodedata.normalize('NFKC',s)).replace('’',"'").replace('‘',"'")
 s=s.strip(' .')
 if f=='travel_mode':
  for key,values in {'foot':['on foot','by foot','walk','walked','walking'],'horse':['horseback','on horseback','by horse','on horse'],'boat':['boat','by boat'],'carriage':['carriage','by carriage'],'coach':['coach','by coach']}.items():
   if s in values:return key
  return s
 if f in ['activity_duration','travel_duration']:s=re.sub(r'^for ','',s)
 if f=='activity_start_time':s=re.sub(r'^(at|on) ','',s)
 if f=='activity_place':s=re.sub(r'^at ','',s)
 if f in ['activity_start_time','activity_place','identity_occupation']:s=re.sub(r'^the ','',s)
 if f=='identity_occupation':s=re.sub(r'^an? ','',s)
 return s
def apply(row,return_pc=False):
 p=deepcopy(row['pc']);g=row['gc']
 changes=[]
 for i,j in adj.person_map(p,g,True)[0].items():
  l,r=p[i],g[j];actor=l['person']['person_name']
  def check(a,b,f,activity):
   u,v=a[f],b[f]
   if u and v and norm(u)!=norm(v) and clean(u,f) and clean(u,f)==clean(v,f):
    changes.append(dict(id=row['id'],source=row['source'],field=f,actor=actor,context=activity,pred=u,gold=v))
    a[f]=v
  check(l['person'],r['person'],'identity_occupation','')
  pn,gn=l['nodes'],r['nodes']
  match={i:j for i,(_,j) in adj.node_map(pn,gn).items() if norm(xyz(pn[i]))==norm(xyz(gn[j]))}
  for a,b in match.items():
   for f in ['activity_place','activity_start_time','activity_duration']:check(pn[a],gn[b],f,xyz(pn[a]))
  ps=[n['sequence']for n in pn]
  if len(ps)!=len(set(ps)):continue
  ed={(e['from_sequence'],e['to_sequence']):e for e in r['edges']}
  targets=set()
  for e in l['edges']:
   if e['from_sequence']not in ps or e['to_sequence']not in ps:continue
   a=ps.index(e['from_sequence']);b=ps.index(e['to_sequence'])
   if a not in match or b not in match or b!=a+1 or match[b]!=match[a]+1:continue
   key=gn[match[a]]['sequence'],gn[match[b]]['sequence']
   if key not in ed or key in targets:continue
   targets.add(key)
   for f in ['travel_mode','travel_duration']:check(e,ed[key],f,xyz(pn[a])+' → '+xyz(pn[b]))
 if return_pc:return p
 if not changes:return row['st'],[]
 res=adj.compare_adjacent(json.dumps({'chains':p}),{'chains':g})
 assert res['json_valid']
 assert all(row['st'][k][z]==v[z]for k,v in res['metrics'].items()for z in ['predicted','gold'])
 return res['metrics'],changes
def total(z):
 m=[x['overall']for x in z]
 return prf(*(sum(x[k]for x in m)for k in ('tp','predicted','gold')))
S={};edits=[]
for k,q in C.items():
 v,es=apply(q);S[k]=v;edits+=es
summary={}
for src in ['real','generated','all']:
 keys=[k for k,c in C.items()if src=='all' or c['source']==src]
 summary[src]={'before':total(C[k]['st']for k in keys),'after':total(S[k]for k in keys),'changes':Counter(t['field']for t in edits if t['id']in keys)}
print(summary)
rng=random.Random(27);rng.shuffle(edits)
dump(here/'attribute_results.json',summary)
csvout(here/'attribute_changes.csv',edits)
lines=[];refs={}
dataset={q['id']:q['text']for q in rows(run/'dataset/test_annotations.jsonl')}
for i,x in enumerate(edits,1):
 a,b=x['pred'],x['gold']
 if rng.randrange(2):a,b=b,a
 lines.append(' '.join(f"{i} {x['field']}: {a} <> {b} | {x['actor']} | {x['context']}".split()))
 refs[i]=dataset[x['id']]
(here/'blind/fields.txt').write_text('\n'.join(lines)+'\n')
dump(here/'blind/fields_passages.json',refs)

