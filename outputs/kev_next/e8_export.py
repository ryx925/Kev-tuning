"""Publish one self-contained Kev adapter per validation budget, plus local inference tools."""
from solo_common import *
import shutil
def issue():
 entry=read("E8/locked.json")["E8"];locked={"E8":dict(choice="E8",records=dict(E8=dict(step=entry["step"],threshold=entry["midpoint"]["threshold"])))};man=read("E8/scores_hashes.json")
 for p,h in man.items():assert sha(p)==h,p
 for preset,w in locked.items():
  name=w['choice'];item=w['records'][name];epoch=item['step']
  assert name.startswith('E') or name=='C'
  root=Path('export',preset);model=root/'adapter';model.mkdir(parents=True,exist_ok=True)
  home=(Path(name) if name=='E1' else Path('runs',name))/f'epoch{epoch}'
  for f in ('adapter_model.safetensors','head.pt','adapter_config.json'):
   assert sha(home/f)==man[(home/f).as_posix()]
   shutil.copy2(home/f,model/f)
  pt=root/'resources';pt.mkdir(exist_ok=True)
  for f in ('kev_api.py','kev_model.py','kev_data.py','kev_checkpoint.py','LICENSE','qwen.json','kev.json'):
   shutil.copy2(pilot/'resources'/f,pt/f)
  (pt/'__init__.py').write_text('',encoding='utf8')
  shutil.copy2('judge.py',root/'judge.py')
  cfg=dict(model='jaredpalmer/kev-0.8b',base='Qwen/Qwen3.5-0.8B-Base',revision=read(pilot/'resources/qwen.json')['sha'],run=name,preset=preset,epoch=epoch,threshold=item['threshold'],rule='accept iff logits[true]-logits[false] >= threshold',instruction=jl('dev.jsonl')[0]['request']['questions']['accept']['instructions'],sha={str((model/f).relative_to(root).as_posix()):sha(model/f) for f in ('adapter_model.safetensors','head.pt','adapter_config.json')})
  dump(root/'model.json',cfg)
  sample='During the school fair, Elena first counted the blue tickets and then distributed blank forms to the visitors.'
  write(root/'example.jsonl',[dict(key=i,text=sample,actor='Elena',g='counted the blue tickets',p=p)for i,p in enumerate(['tallied the blue tickets','counted the blank forms','tallied the blue tickets and handed out forms'],1)])
  (root/'README.md').write_text(f"""# Kev 单模型判别器 · {preset}

训练组 {name}，第 {epoch} {'轮' if name=='E1' else '步'}，阈值 {item['threshold']}。加载单一 LoRA 和原生判别头。使用 Kev 自身的 Qwen3.5-0.8B-Base 权重，版本 {cfg['revision']}，基座未打包。无外部判别器、检索、生成或集成。结果为未校准的 logit 分差。

输入为 UTF-8 JSONL，每行提供唯一 key、英文正文 text、行动人 actor、参考名 g、候选名 p。窗口按参考名和行动人定位。仅适用于已有配对的活动名称，不执行抽取、配对或修补漏抽。一次只选一个目录，各档单独使用。

在本机 WSL 本目录调用以下命令，输出文件需尚不存在。

~~~bash
source ~/.venvs/sftrl/bin/activate
flock /tmp/ryx_kev_sft.lock python -B judge.py --input example.jsonl --output local_result.jsonl
~~~

移到其他目录时额外指定 --base 指向已下载的对应基座。需要 CUDA、PyTorch、Transformers、PEFT 和 Kev 接口依赖，原始版本见 ../../E1/log.json。训练数据可能含构造标签和 SFT 候选，验证票来自 AI 复核，仅供离线研究。
""",encoding='utf8')
  print(preset,name,epoch,cfg['threshold'])
if __name__=='__main__':issue()

