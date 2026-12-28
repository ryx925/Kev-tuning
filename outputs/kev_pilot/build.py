"""Pilot synthesis. No cross-genre data or original validation/test labels are training inputs."""
from prepare import *
from collections import defaultdict
INSTR='Is the candidate an acceptable description of the same activity by this actor? Allow paraphrases and omitted incidental detail. Require the same core action, essential object, roles, completion and event scope. Reject unsupported additions.'
def clean(x):return ' '.join(x.split())
def window(text,g):
 # Fixed 115 words. Token overlap with reference only. Never rank using the candidate.
 w=text.split()
 focus=set(re.findall('[a-z0-9]+',g.lower()))-set('a an and in with for from at by of on that as his her the to their my it is me'.split())
 if len(w)<=115:return ' '.join(w)
 scores=[sum(1+min(9,len(t))/10 for t in re.findall('[a-z0-9]+',z.lower()) if t in focus) for z in w]
 i=max(range(len(w)),key=lambda j:sum(scores[j:j+16]))
 i=max(0,min(len(w)-115,i-49))
 return ' '.join(w[i:i+115])
def kev(r,context=True,labeled=False):
 state=dict(actor=r['actor'],reference_activity=r['g'],candidate_activity=r['p'])
 if context:state={'passage':r['passage'],**state}
 q=dict(type='noul',instructions=INSTR)
 if labeled:q['label']=bool(r['y'])
 return dict(state=state,questions={'accept':q})
def build():
 rng=random.Random(1227)
 base=rows(ds/'train.jsonl')
 synth=[];challenge=[]
 def pair(dest,k,actor,g,good,bad,kind,txt,ident,group,source):
  assert len({norm(g),norm(good),norm(bad)})==3 and len(good)>2
  for j,z in enumerate((bad,good)):
   dest.append(dict(key=k+f'_{j}',event=k,id=ident,group=group,source=source,actor=actor,g=g,p=z,y=j,kind=kind,passage=window(txt,g)))
 repl={'bought':('purchased','sold'),'sold':('made a sale of','purchased'),'discussed':('talked about','ignored'),'inspected':('examined','destroyed'),'examined':('inspected','discarded'),'wrote':('authored','read'),'attended':('was present at','missed'),'met':('met with','avoided'),'received':('got','refused'),'watched':('observed','filmed'),'repaired':('fixed','broke'),'ate':('consumed','prepared'),'delivered':('brought','lost'),'asked':('inquired of','ignored'),'spoke to':('talked to','wrote to'),'dined':('had dinner','had breakfast'),'visited':('paid a visit to','telephoned'),'mended':('fixed','damaged'),'stayed':('remained','refused to stay'),'prepared':('got ready','cancelled'),'recorded':('made a record of','erased'),'counted':('tallied','lost'),'checked':('examined','discarded'),'observed':('watched','ignored'),'showed':('displayed','hid'),'paid':('paid out','received'),'listened to':('heard','ignored'),'invited':('extended an invitation to','turned away'),'carried':('transported','dropped'),'reviewed':('examined','destroyed'),'breakfasted':('had breakfast','had dinner'),'saw':('caught sight of','did not see'),'heard':('was told','did not hear')}
 bins=defaultdict(list)
 for row in base:
  for ci,c in enumerate(row['chains']):
   for ni,n in enumerate(c['nodes']):
    g=clean(n['activity_name']);k=row['id'];a=c['person']['person_name']
    if not a or not 3<=len(g.split())<=14 or re.search(r'\b(and|or|but|never|not|if)\b',g,re.I):continue
    v=next((s for s in repl if g.lower().startswith(s+' ')),None)
    if v in ('prepared','asked','heard','saw','delivered','sold','stayed','met','paid','showed'):continue
    if v and not re.search(r'^(with|to|out|up|down|for|off|back|away|through|about|over|into|on|of|that)\b',g[len(v)+1:],re.I):
     plus,minus=repl[v]
     bins[v].append((f'{k}/{ci}/{ni}',a,g,plus+g[len(v):],minus+g[len(v):],'action',row['text'],k,ix[k]['split_group'],ix[k]['source']))
    place=clean(n['activity_place'] or '')
    if len(place)>3 and len(place.split())<6 and place.lower() in clean(row['text']).lower() and place.lower() not in g.lower() and not re.search(r'\b(in|at|near|to|from|into|on|outside)\b',g,re.I):
     bins['place'].append((f'{k}/{ci}/{ni}',a,g,g+' at '+place, None,'place',row['text'],k,ix[k]['split_group'],ix[k]['source']))
 used=set();gold=set()
 for vals in bins.values():rng.shuffle(vals)
 def select(keys,count):
  size=len(synth)+count*2
  while len(synth)<size:
   for v in keys:
    if len(synth)>=size:break
    while bins[v]:
     t=list(bins[v].pop())
     if t[-3] in used or norm(t[2]) in gold:continue
     used.add(t[-3]);gold.add(norm(t[2]))
     if v=='place':
      pl=next(q for q in places if q.lower() not in t[6].lower() and q.lower() not in t[2].lower())
      places.append(places.pop(places.index(pl)))
      t[4]=t[2]+' at '+pl
      if len(synth)%4==0:
       t[2],t[3]=t[3],t[2];t[5]='shorten'
     if t[2]=='ate in silence':t[3]='had a meal in silence'
     if t[2]=='received the Clark family':t[3]='welcomed the Clark family'
     if t[2]=='carried the knife in':t[3]='brought the knife inside'
     if t[2].lower().startswith('discussed '):t[4]='cancelled the discussion of '+t[2][10:]
     if t[2].lower().startswith('listened to '):t[3]='gave ear to '+t[2][12:]
     pair(synth,*t);break
   if not any(bins[v] for v in keys):break
  assert len(synth)==size,(len(synth),size)
 places=[t[3][len(t[2])+4:] for t in bins['place']]
 select([v for v in bins if v!='place'],104)
 select(['place'],56)
 # Matched counterfactuals: identical actor/reference/candidate, evidence switched.
 ops=['sorted the invoices','signed the lease','read the report','opened the chest','cleaned the lens','weighed the parcels','painted the fence','printed the notices','baked a loaf','unpacked the samples','copied the itinerary','drew a map']
 held=['folded the towels','examined the seal','stamped the tickets','wound the clock','tuned the piano','replaced the fuse','tested the compass','packed the instruments']
 def swaps(dest,prefix,actions,n,actorlist):
  for i in range(n):
   a=actorlist[i%len(actorlist)];g=actions[i%len(actions)];key=prefix+str(i)
   u,v=rng.sample('Monday Tuesday Wednesday Thursday Friday Saturday Sunday'.split(),2)
   if i%2:u,v=rng.sample(['the courtyard','the workshop','the hall','the studio','the cellar','the garden','the shed'],2)
   for j,(pos,neg) in enumerate([(u,v),(v,u)]):
    p=('in ' if i%2 else 'on ')+pos
    bad=('in ' if i%2 else 'on ')+neg
    if prefix=='held':
     text=f'The log lists two entries for {a}. The first says that {a} {g} {p}. The second notes that {a} rested {bad}.'
    else:
     text=rng.choice([f'{a} {g} {p}. {a} wrote a short note {bad}.', f'{bad.capitalize()}, {a} took a break. {a} {g} {p}.', f'{p.capitalize()}, {a} {g}. Nothing was scheduled {bad}.'])
    pair(dest,key+'_'+str(j),a,g,g+' '+p,g+' '+bad,'place_swap' if i%2 else 'day_swap',text,key+str(j),key,'constructed')
 swaps(synth,'train',ops,48,['Marta','Oliver','Anne','Victor','Owen','Isabel','Florence'])
 swaps(challenge,'held',held,24,['Mina','Lucia','Tobias','Lucas','Greta'])
 assert len(synth)==512 and len(challenge)==96
 dump(data/'train_pairs.jsonl',synth);dump(data/'challenge.jsonl',challenge)
 dump(data/'kev_train.jsonl',[kev(r,labeled=True) for r in synth])
 db={r['id']:r for sp in ('validation','test') for r in rows(ds/(sp+'.jsonl'))}
 real=rows(data/'real.jsonl')
 for r in real:r['passage']=window(db[r['id']]['text'],r['g'])
 evals=real+[dict(r,split='challenge') for r in challenge]
 assert not {(norm(x['g']),norm(x['p'])) for x in evals}&{(norm(x['g']),norm(x['p'])) for x in synth}
 dump(data/'eval_inputs.jsonl',[dict(key=r['key'],request=kev(r)) for r in evals])
 print(Counter((r['kind'],r['source']) for r in synth))
if __name__=='__main__':build()
