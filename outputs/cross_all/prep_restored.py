"""Prepare ONLY the 335 unseen inputs from the release's authorized local restore.
Pass the directory containing supplemental_850.jsonl and sources_335.csv. No passwords.
"""
import json,csv,hashlib,sys,io
from collections import Counter
from pathlib import Path
base=Path(__file__).resolve().parent;sup=base/'input/supplemental'
def check(ok,why):
 if not ok:raise ValueError(why)
def lines(b):
 out={json.loads(l)['id']:l for l in b.splitlines(keepends=True)}
 check(len(out)==len(b.splitlines()),'Repeated ID')
 return out
def main(src):
 check(not any((p/'.git').exists()for p in [base,*base.parents]),'Use a private analysis folder outside Git')
 b=(src/'supplemental_850.jsonl').read_bytes()
 manifest=json.loads((base/'input/manifest.json').read_bytes())
 check(hashlib.sha256(b).hexdigest()==manifest['reconstruction_sha256']['supplemental_850'],'Restored data hash mismatch')
 full=lines(b);public=lines((sup/'public_515.jsonl').read_bytes())
 check(all(full[k]==v for k,v in public.items())and len(public)==515,'Public subset mismatch')
 extra={k:v for k,v in full.items()if k not in public}
 audit=list(csv.DictReader((src/'sources_335.csv').open(encoding='utf-8-sig',newline='')))
 byid={x['id']:x for x in audit}
 check(len(extra)==len(audit)==335 and set(byid)==set(extra),'Unexpected list of restricted IDs')
 buf=io.StringIO(newline='');writer=csv.writer(buf);writer.writerow(['id','split','genre','source_code','word_count']);count=Counter()
 for k,v in extra.items():
  r=byid[k];g=r.get('genre') or r.get('采样组');s=r.get('source_code') or r.get('来源代码')
  check(g and s,'Unknown sources header, need genre and source_code');count[g]+=1
  writer.writerow([k,'supplemental',g,s,len(json.loads(v)['text'].split())])
 check(count==Counter({'个人游记':35,'现代个人生活日记':150,'社交媒体长帖':150}),'Check category names in restored sources')
 files={sup/'restricted_335.jsonl':b''.join(extra.values()),sup/'index_335.csv':buf.getvalue().encode('utf-8-sig')}
 for p,data in files.items():check(not p.exists() or p.read_bytes()==data,'Existing data differs')
 for p,data in files.items():
  if not p.exists():
   with p.open('xb') as f:f.write(data)
 print('Additional private subset verified',len(extra))
if __name__=='__main__':main(Path(sys.argv[1]))

