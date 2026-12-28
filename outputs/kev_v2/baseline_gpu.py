"""Separate processes for the held-out 169 cases. All inputs are unlabelled."""
from prepare_round import *
import time,torch,math
from research.strategy import qwen_message
from transformers import AutoTokenizer,AutoModelForSequenceClassification,AutoModelForCausalLM,DynamicCache
sys.path.insert(0,str(pilot.resolve()))
from resources.kev_model import DecisionModel,load_tokenizer
from resources.kev_api import SystemOneRequest,to_record
import peft
from safetensors.torch import load_file
ev=jl('pilot_ext.jsonl')
@torch.inference_mode()
def qwen():
 path=Path.home()/'projects/RL-test/models/Qwen3-4B'
 tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
 def encode(a,b,c):
  return tok.encode(tok.apply_chat_template(qwen_message(a,b,c),tokenize=False,add_generation_prompt=True,enable_thinking=False),add_special_tokens=False)
 keys=[(r['request']['state']['reference_activity'],r['request']['state']['candidate_activity'],r['q_actor']) for r in ev]
 rev=[(b,a,c) for a,b,c in keys];work=sorted(set(keys+rev))
 ss=[encode(*v) for v in work];n=0
 for z in zip(*ss):
  if len(set(z))!=1:break
  n+=1
 prefix=ss[0][:n];ss=[z[n:] for z in ss];ids=sorted(range(len(ss)),key=lambda i:len(ss[i]))
 vocab=[tok.encode(z,add_special_tokens=False)[0] for z in ['Yes','No']]
 assert vocab==[9454,2753]
 net=AutoModelForCausalLM.from_pretrained(path,device_map={'':0},dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).eval()
 proj=net.lm_head.weight[vocab,:].float()
 res={};t=time.perf_counter()
 cache=net.model(input_ids=torch.tensor([prefix],device='cuda'),use_cache=True).past_key_values
 def batch(todo):
  b=len(todo);m=max(len(ss[i]) for i in todo)
  pkv=DynamicCache(ddp_cache_data=((x.expand(b,-1,-1,-1),y.expand(b,-1,-1,-1)) for x,y,*_ in cache))
  ix=torch.tensor([ss[i]+[tok.pad_token_id]*(m-len(ss[i]))for i in todo],device='cuda')
  last=torch.tensor([len(ss[i])-1 for i in todo],device='cuda')
  h=net.model(input_ids=ix,past_key_values=pkv,use_cache=True).last_hidden_state
  return ((h[torch.arange(b),last].float()@proj.T).softmax(-1)[:,0]).tolist()
 i=0
 while i<len(ids):
  todo=ids[i:i+(48 if len(ss[ids[i]])<90 else 24)]
  for j,v in zip(todo,batch(todo)):res[work[j]]=v
  i+=len(todo)
 print('qwen pairs',len(ev),'seconds',time.perf_counter()-t,'MiB',torch.cuda.max_memory_allocated()/2**20)
 return {r['key']:[res[a],res[b]] for a,b,r in zip(keys,rev,ev)}
@torch.inference_mode()
def nli():
 path=Path('../nli_activity_4b/weights/base')
 assert sha(path/'model.safetensors')==read('../nli_activity_4b/base_verified.json')['sha256']['model.safetensors']
 tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
 m=AutoModelForSequenceClassification.from_pretrained(path,local_files_only=True).to('cuda').eval()
 assert m.config.id2label[0]=='entailment'
 out={};t=time.perf_counter()
 for ab in (['reference_activity','candidate_activity'],['candidate_activity','reference_activity']):
  for i in range(0,len(ev),32):
   rr=ev[i:i+32]
   inp=tok(*[[r['request']['state'][a]for r in rr] for a in ab],padding=True,truncation=False,return_tensors='pt').to('cuda')
   ps=m(**inp).logits.float().softmax(-1)[:,0].tolist()
   for r,p in zip(rr,ps):out.setdefault(r['key'],[]).append(p)
 print('nli pairs',len(ev),'seconds',time.perf_counter()-t,'MiB',torch.cuda.max_memory_allocated()/2**20)
 return out
@torch.inference_mode()
def kev():
 base=pilot/'resources/qwen';ck=pilot/'runs/kev/epoch1'
 tok=load_tokenizer(str(base))
 m=DecisionModel(str(base),tok,'cuda',lora=16,dtype=torch.float32,head_dim=256)
 m.lm.config.use_cache=False
 w=load_file(str(ck/'adapter_model.safetensors'));peft.set_peft_model_state_dict(m.lm,w)
 got=peft.get_peft_model_state_dict(m.lm)
 assert len(w)==372 and all(torch.equal(got[q].cpu(),v) for q,v in w.items())
 m.head.load_state_dict(torch.load(ck/'head.pt',map_location='cpu',weights_only=True)['head'])
 m.eval();m.head.temperature=1.
 xs=[m.encode(tok,to_record(SystemOneRequest(**r['request']))[0],strict=True,max_state=1024,max_branch=1280) for r in ev]
 order=sorted(range(len(xs)),key=lambda i:len(xs[i]['ids']))
 out={};t=time.perf_counter()
 with torch.autocast('cuda',dtype=torch.bfloat16):
  for i in range(0,len(order),12):
   ii=order[i:i+12]
   vals=torch.stack([x[0].float() for x in m.forward_batch([xs[j] for j in ii])]).softmax(-1)[:,1].tolist()
   for j,v in zip(ii,vals):out[ev[j]['key']]=v
 print('kev1 pairs',len(ev),'seconds',time.perf_counter()-t,'MiB',torch.cuda.max_memory_allocated()/2**20)
 return out
if __name__=='__main__':
 name=sys.argv[1];func=dict(kev=kev,nli=nli,qwen=qwen)[name]
 result=func();assert len(result)==169;dump(f'ext_{name}.json',result)
