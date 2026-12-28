from pathlib import Path
import json,hashlib,sys,os
os.chdir(Path(__file__).resolve().parent)
part=sys.argv[1]
assert part in ['public','restricted']
f=Path('input/supplemental')/('public_515.jsonl' if part=='public' else 'restricted_335.jsonl')
if part=='public':
 assert hashlib.sha256(f.read_bytes()).hexdigest()==dict((l.split()[1],l.split()[0])for l in Path("input/SHA256SUMS").read_text().splitlines())['supplemental/public_515.jsonl']
rows=[json.loads(x) for x in f.read_bytes().splitlines()]
assert len(rows)==len({x['id'] for x in rows})==(515 if part=='public' else 335)
p=Path(f'inputs_{part}.jsonl')
p.write_bytes(''.join(json.dumps(dict(id=x['id'],text=x['text']),ensure_ascii=False)+'\n'for x in rows).encode())
print(len(rows),hashlib.sha256(p.read_bytes()).hexdigest())
