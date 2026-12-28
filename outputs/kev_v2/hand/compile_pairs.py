"""Recreate manually authored training pairs while checking provenance and transcript evidence."""
from survey import *
def create():
 seen=set()
 out=[]
 for ln in Path('edits.txt').read_text(encoding='utf-8-sig').splitlines():
  if not ln.strip() or ln.startswith('#'):continue
  num,kind,good,bad,left,right=ln.strip().split('|')
  x=all_r[int(num)].copy()
  x.pop('snippet')
  assert x['id'] in meta and x['id'] not in seen,num
  seen.add(x['id'])
  src=train[x['id']];ch=src['chains'][x['ci']]
  n=ch['nodes'][x['ni']]
  assert x['actor']==ch['person']['person_name'] and x['g']==n['activity_name']
  assert len(set([norm(z).casefold()for z in [good,bad,x['g']]]))==3,num
  txt=norm(src['text']);q=txt.lower();g=norm(x['g']).lower()
  pos=q.index(g)
  i=q.rfind(left.lower(),0,pos+len(g)) if left else pos
  j=q.find(right.lower(),pos) if right else pos+len(g)
  if i<0 or j<0 or i>pos or j+len(right)<pos+len(g) or j-i>650:raise ValueError((num,left,right,i,j,pos,txt[max(0,pos-145):pos+len(g)+120]))
  ev=txt[i:j+len(right)]
  assert ev in txt and g in ev.lower() and good.strip()==good and bad.strip()==bad
  out.append(dict(**x,good=good,bad=bad,kind=kind,evidence=ev))
 print(len(out),'events',len(set(meta[x['id']]for x in out)),'books',Counter(x['kind']for x in out))
 tmp=Path('events.tmp')
 tmp.write_bytes(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in out).encode())
 tmp.replace('events.jsonl')
 return out
if __name__=='__main__':create()
