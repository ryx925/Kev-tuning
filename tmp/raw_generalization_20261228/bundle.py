from xlverify import *
from collections import Counter
import shutil
T=out;root=T.parent;cx=root/'cross_all';q=T/'04_分组与来源';k=T/'03_Kev_NLI'
def rows(p):
 with p.open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def jl(p):return list(map(json.loads,p.read_bytes().splitlines()))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
xlverify()
shutil.copyfile(here/'recheck.json',q/'recheck.json')
d=T/'05_逐对原件';d.mkdir(exist_ok=True)
for fn in ['external.jsonl','public_pairs.jsonl','vote_a.csv','vote_b.csv','public_a.csv','public_b.csv','ext_nli.json','pub_nli.json']:
 p=root/'kev_v2'/fn;shutil.copyfile(p,d/fn);assert sha(p)==sha(d/fn)
rawp=root/'kev_next/all_details.csv'
cols=[x for x in rows(rawp)if x['split'] in ('public','external')]
with (d/'kev_next_841.csv').open('w',encoding='utf-8-sig',newline='')as f:
 w=csv.DictWriter(f,fieldnames=list(cols[0]));w.writeheader();w.writerows(cols)
assert rows(d/'kev_next_841.csv')==cols
for r in rows(q/'原件来源与校验.csv'):assert r['SHA256']==sha(T/r['交付文件'])==sha(root.parent/r['原文件'])
a=T/'02_逐篇对照';allrows=jl(a/'逐篇对照_715.jsonl')
sr={x['id']:x for f in [root/'sft_cross_genre/predictions.jsonl',cx/'pred_public.jsonl']for x in jl(f)}
assert len(sr)==len(allrows)==715
ori={x['id']:x for x in jl(a/'原始预测_715.jsonl')};assert ori==sr
by=set()
for path in (a/'按文体').glob('*.jsonl'):
 data=jl(path);assert all(r['genre']==data[0]['genre']for r in data)
 assert all(r['id']not in by for r in data);by.update(x['id']for x in data)
assert by==sr.keys()
kv={x['key']:x for x in rows(k/'pairs_841.csv')}
assert len(kv)==841 and all(all(kv[x['key']][c]==v for c,v in x.items()) for x in cols)
assert set(kv)=={x for r in allrows for x in r['pair_keys']}
assert len(jl(k/'requests_841.jsonl'))==841
for r,v in zip(allrows,rows(a/'行号索引.csv'),strict=True):
 assert r['id']==v['id']and sr[r['id']]['raw_output']==r['raw_output']
 assert hashlib.sha256(r['raw_output'].encode()).hexdigest()==v['raw_output_sha256']
assert {x['id']for x in jl(a/'无效输出_15.jsonl')}=={x['id']for x in allrows if not x['evaluation']['json_valid']}
assert len(jl(a/'活动节点.jsonl'))==9235 and len(jl(a/'有向边.jsonl'))==4932
assert (k/'README.md').is_file()
assert (d/'README.md').is_file()
assert json.loads((q/'recheck.json').read_bytes())['status']=='matched'
docs={p.relative_to(T).as_posix():p for p in T.rglob('*')if p.is_file()and p.name!='SHA256SUMS.txt' and not p.name.endswith('.inspect.ndjson')}
assert all('restricted'not in f and not f.endswith(('.zip','.log','.pt','.safetensors','.py')) for f in docs)
sums={name:sha(p)for name,p in sorted(docs.items())}
manifest=T/'SHA256SUMS.txt';manifest.write_text(''.join(f'{h}  {name}\n'for name,h in sums.items()),encoding='utf8')
dest=root/'跨文体泛化实验原始结果_715篇.zip'
with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6)as archive:
 for name,p in sorted(docs.items()):archive.write(p,name)
 archive.write(manifest,manifest.name)
with zipfile.ZipFile(dest)as archive:
 assert len(archive.namelist())==len(sums)+1
 for name,h in sums.items():assert hashlib.sha256(archive.read(name)).hexdigest()==h
 print('files',len(archive.namelist()),'bytes',dest.stat().st_size,'SHA256',sha(dest))
