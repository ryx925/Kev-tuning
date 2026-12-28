from solo_common import *
from judge import loc
def prep():
 source={x['id']:x['text']for x in jl(ds/'validation.jsonl')};keys={x['key']:x['id']for x in jl(pilot/'data/real.jsonl') if x['split']=='validation'}
 items=[]
 for x in jl('dev.jsonl'):
  k=x['key'];r=x['request']['state'];text=source[keys[k]]
  assert loc(text,r['reference_activity'],r['actor'])==r['passage']
  items.append(dict(key=k,text=text,actor=r['actor'],g=r['reference_activity'],p=r['candidate_activity']))
 assert len(items)==211;write('cli_demo_input.jsonl',items)
 print('verified all 211 validation windows')
def validate(preset):
 cfg=read(Path('export',preset,'model.json'))
 data=jl(f'cli_{preset}.jsonl')
 old=read(Path(cfg['run'],f"e{cfg['epoch']}.json"))
 assert len(data)==len(old)==211 and {r['key']for r in data}==set(old)
 maxdiff=max(abs(x['score']-old[x['key']])for x in data)
 mismatches=sum(int(x['accept']!=(old[x['key']]>=cfg['threshold']))for x in data)
 print(preset,len(data),'max diff',maxdiff,'mismatches',mismatches)
 assert maxdiff<1e-5 and not mismatches
 dump(f'export/{preset}/verification.json',dict(samples=len(data),maxdiff=maxdiff,mismatches=mismatches,adapter=cfg['sha']['adapter/adapter_model.safetensors'],script_sha256=sha(f'export/{preset}/judge.py')))
if __name__=='__main__':
 if len(sys.argv)==1:prep()
 else:validate(sys.argv[1])

