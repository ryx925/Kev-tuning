from solo_common import *
rows=jl('hard_b.jsonl');old=jl('expanded_sources.jsonl');src=Path('hard_b.jsonl').read_bytes();expected=read('audit.json')['sha256']['hard_b.jsonl']
refs={(r['event'],r['y']):r['p'] for r in old if r['origin']=='hard_b'}
if sha('hard_b.jsonl')==expected:sys.exit(0)
for r in rows:
 k=f"{r['id']}/{r['ci']}/{r['ni']}"
 if (k,1) not in refs:continue
 for y,n in enumerate(['bad','good']):
  if r[n]!=refs[k,y]:
   print(k,n,r[n],'=>',refs[k,y])
   r[n]=refs[k,y]
for compact in (True,False):
 raw=[json.dumps(x,ensure_ascii=False,separators=(',',':') if compact else None)for x in rows]
 for eol in ['\n','\r\n']:
  for bom in [b'',b'\xef\xbb\xbf']:
   data=bom+(eol.join(raw)+eol).encode()
   if hashlib.sha256(data).hexdigest()==expected:
    print('matched frozen hash exactly',expected)
    (Path('revisions')).mkdir(exist_ok=True)
    Path('revisions/unused_b.jsonl').write_bytes(src)
    Path('hard_b.jsonl').write_bytes(data)
    sys.exit(0)
print('unmatched',src[:120],src[-50:])
