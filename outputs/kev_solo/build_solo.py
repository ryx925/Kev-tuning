from solo_common import *
def clean(x):return ' '.join(x.split())
def loc(text,g,actor,limit=196):
 words=text.split();s=' '.join(words);ref=clean(g).lower()
 if len(words)<=limit:return s
 offset=s.lower().find(ref)
 if offset>=0:center=len(s[:offset].split())+len(ref.split())//2
 else:
  def toks(v):return set(re.findall(r'[a-z0-9]+',v.lower()))-set('the his her she that have their our yet they are was from had for and to an of at he him as you me it a in by'.split())
  a=toks(actor);q=toks(g)
  pts=[sum((2+min(10,len(t))/5 if t in q else .4 if t in a else 0) for t in toks(v))for v in words]
  center=max(range(len(words)),key=lambda i:sum(pts[i:i+26]))+13
 start=max(0,min(len(words)-limit,center-limit//2))
 return ' '.join(words[start:start+limit])

def canonical(x):return clean(x).casefold()
def main():
 tr={x['id']:x for x in jl(ds/'train.jsonl')}
 ref={r['id']:r for r in csvrows(ds/'index.csv') if r['split']=='train'}
 assert set(tr)==set(ref)
 past=jl(v2/'v2_sources.jsonl');train=jl(v2/'v2_train.jsonl');old=read(v2/'run/log.json')
 assert len(train)==len(past)==674 and sha(v2/'v2_train.jsonl')==old['sha256']['v2_train.jsonl']
 instr=train[0]['questions']['accept']['instructions'];seen={r['event']for r in past}
 new=[];dups=Counter();aud=[]
 for part in ['a','b','c']:
  entries=jl('hard_'+part+'.jsonl')
  for r in entries:
   idx,ci,ni=r['id'],r['ci'],r['ni']
   event=f'{idx}/{ci}/{ni}'
   if event in seen:dups[part]+=1;continue
   seen.add(event)
   assert idx in tr and ref[idx]['source']==('generated' if part=='a' else 'real')
   src=tr[idx];ch=src['chains'][ci];a=ch['person']['person_name'];g=ch['nodes'][ni]['activity_name']
   assert (a,g)==(r['actor'],r['g']),r
   assert len(set(canonical(t) for t in [g,r['bad'],r['good']]))==3 and all(r[k].strip()for k in ['bad','good','kind']),r
   ctx=loc(src['text'],g,a);assert ctx in clean(src['text'])
   aud.append(dict(event=event,unit=part,category=r['kind'],book=ref[idx]['book'] if 'book'in ref[idx] else ref[idx]['split_group'],reference_in_context=int(canonical(g) in canonical(ctx))))
   for y,p in enumerate([r['bad'].strip(),r['good'].strip()]):
    train.append(dict(state=dict(passage=ctx,actor=a,reference_activity=g,candidate_activity=p),questions={'accept':dict(type='noul',instructions=instr,label=bool(y))}))
    new.append(dict(event=event,id=idx,actor=a,g=g,p=p,y=y,kind=r['kind'],origin='hard_'+part))
 allsrc=past+new
 assert len(train)==len(allsrc)==2*len(seen)
 check={(canonical(x['g']),canonical(x['p'])) for x in allsrc}
 held={tuple(canonical(x['request']['state'][i])for i in ('reference_activity','candidate_activity'))for x in jl('dev.jsonl')+jl('test_inputs.jsonl')}
 assert not (held&check)
 for i,(q,r) in enumerate(zip(train,allsrc)):
  s=q['state']
  assert r['y']==int(q['questions']['accept']['label'])==i%2
  assert (s['actor'],s['reference_activity'],s['candidate_activity'])==(r['actor'],r['g'],r['p'])
  if i%2:assert all(train[i-1]['state'][t]==s[t] for t in ('passage','actor','reference_activity'))
 write('expanded.jsonl',train);write('expanded_sources.jsonl',allsrc);csvout('additions.csv',aud)
 summary=dict(n=len(train),events=len(seen),new_rows=len(new),units=Counter(x['origin']for x in allsrc),duplicates=dups,types=Counter(x['kind']for x in new),literal_refs=sum(r['reference_in_context']for r in aud),new_events=len(aud),overlap=len(held&check),sha256={str(p):sha(p)for p in ['expanded.jsonl','expanded_sources.jsonl','hard_a.jsonl','hard_b.jsonl','hard_c.jsonl',ds/'train.jsonl',v2/'v2_train.jsonl','build_solo.py']})
 dump('audit.json',summary)
 print(summary)
if __name__=='__main__':main()
