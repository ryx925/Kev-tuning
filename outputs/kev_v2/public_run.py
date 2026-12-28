"""Additional assessment only. Never read public votes or tune on these scores."""
from prepare_round import *
pub=Path('../cross_all')
def prepare_pub():
 pc={r['id']:r['raw_output'] for r in jl(pub/'pred_public.jsonl')}
 tx={r['id']:r['text']for r in jl(pub/'inputs_public.jsonl')}
 assert len(pc)==515 and set(pc)==set(tx)
 s1=[];s2=[];pairs=jl('public_pairs.jsonl')
 assert not {(clean(x['g']).lower(),clean(x['p']).lower())for x in jl('v2_sources.jsonl')}&{(clean(x['g']).lower(),clean(x['p']).lower())for x in pairs}
 for x in pairs:
  i=x['id'];a=x['actor'];g=x['g'];p=x['p'];t=tx[i]
  s=json.loads(pc[i])['chains'][x['pi']]['person']['person_name']
  s1.append(dict(key=x['key'],request=make(a,g,p,pilotwin(t,g)),q_actor=a if s==a else s+' / '+a))
  s2.append(dict(key=x['key'],request=make(a,g,p,loc(t,g,a))))
 write('public_old.jsonl',s1);write('public_new.jsonl',s2)
 dump('pub_audit.json',dict(n=len(s1),sha={str(p):sha(p) for p in [pub/'pred_public.jsonl','public_pairs.jsonl','public_old.jsonl','public_new.jsonl','frozen_v2.json','extension_plan.json']}))
 print('prepared',len(s1))
def run():
 name=sys.argv[1]
 if name=='prepare':return prepare_pub()
 import baseline_gpu as gpu
 if name in ['kev','nli','qwen']:
  gpu.ev=jl('public_old.jsonl');out=getattr(gpu,name)()
  assert len(out)==len(gpu.ev)
  dump(f'pub_{name}.json',out)
  return
 import torch,time,peft,math
 from train_round import DecisionModel,load_tokenizer,load_file,to_record,SystemOneRequest,guard
 assert name in ('e1','e2')
 ck=Path('run')/f'epoch{name[-1]}';base=pilot/'resources/qwen';ev=jl('public_new.jsonl')
 tok=load_tokenizer(str(base))
 m=DecisionModel(str(base),tok,'cuda',lora=16,dtype=torch.float32,head_dim=256)
 m.lm.config.use_cache=False
 w=load_file(str(ck/'adapter_model.safetensors'));peft.set_peft_model_state_dict(m.lm,w)
 got=peft.get_peft_model_state_dict(m.lm)
 assert len(w)==372 and all(torch.equal(got[q].cpu(),v) for q,v in w.items())
 m.head.load_state_dict(torch.load(ck/'head.pt',map_location='cpu',weights_only=True)['head'])
 m.eval();m.head.temperature=1.
 xs=[m.encode(tok,to_record(SystemOneRequest(**r['request']))[0],strict=True,max_state=1280,max_branch=1536) for r in ev]
 order=sorted(range(len(xs)),key=lambda i:len(xs[i]['ids']));out={};t=time.perf_counter()
 with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
  for i in range(0,len(order),12):
   if i%120==0:guard()
   ii=order[i:i+12]
   vals=torch.stack([x[0].float() for x in m.forward_batch([xs[j] for j in ii])])
   for j,v in zip(ii,(vals[:,1]-vals[:,0]).tolist()):out[ev[j]['key']]=v
 assert len(out)==len(ev) and all(math.isfinite(v)for v in out.values())
 dump(f'pub_{name}.json',out)
 print(name,len(out),'seconds',time.perf_counter()-t,'MiB',torch.cuda.max_memory_allocated()/2**20)
if __name__=='__main__':run()
