from solo_common import *
from judge import loc
import subprocess,shutil
def prep():
 source={x['id']:x['text']for p in [ds/'validation.jsonl',ds/'test.jsonl','../sft_cross_genre/input/generalization/test.jsonl','../cross_all/input/supplemental/public_515.jsonl']for x in jl(p)}
 keys={x['key']:x['id']for p in [pilot/'data/real.jsonl',v2/'external.jsonl',v2/'public_pairs.jsonl']for x in jl(p)}
 items=[]
 for x in jl('dev.jsonl')+jl('test_inputs.jsonl'):
  k=x['key'];r=x['request']['state'];text=source[keys[k]]
  assert loc(text,r['reference_activity'],r['actor'])==r['passage'],k
  items.append(dict(key=k,text=text,actor=r['actor'],g=r['reference_activity'],p=r['candidate_activity']))
 assert len(items)==1265;write('cli_demo_input.jsonl',items)
 print('verified all 1265 input windows')
def check():
 cache={}
 for preset in read('locked.json'):
  folder=Path('export',preset)
  cfg=read(folder/'model.json');a=cfg['sha'];root=Path('E1')if cfg['run']=='E1'else Path('runs',cfg['run'])
  old=read(root/f"full{cfg['epoch']}.json")
  marker=tuple(sorted(a.values()));dest=Path(f'cli_{preset}.jsonl')
  for rel,digest in a.items():assert sha(folder/rel)==digest
  if marker not in cache:
   if not dest.exists():
    subprocess.run([sys.executable,'-B',str(folder/'judge.py'),'--input','cli_demo_input.jsonl','--split','211','--output',str(dest)],check=True)
   cache[marker]=dest
  src=cache[marker];raw=jl(src)
  assert len(raw)==len(old)==1265 and {r['key']for r in raw}==set(old)
  if dest!=src:
   raw=[dict(x,preset=preset,threshold=cfg['threshold'],accept=x['score']>=cfg['threshold']) for x in raw]
   write(dest,raw)
  assert all(x['accept']==(x['score']>=cfg['threshold']) and x['threshold']==cfg['threshold'] for x in raw)
  maxdiff=max(abs(x['score']-old[x['key']])for x in raw)
  mismatches=sum(int(x['accept']!=(old[x['key']]>=cfg['threshold']))for x in raw)
  print(preset,len(raw),'max diff',maxdiff,'mismatches',mismatches,flush=True)
  dump(folder/'verification.json',dict(samples=len(raw),dev=211,held=1054,maxdiff=maxdiff,mismatches=mismatches,verified_from=src.name,adapter=a['adapter/adapter_model.safetensors'],script_sha256=sha(folder/'judge.py')))
  assert maxdiff<1e-5 and not mismatches
if __name__=='__main__':
 prep()
 if len(sys.argv)>1:check()
