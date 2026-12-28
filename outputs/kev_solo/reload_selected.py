from solo_common import *
import subprocess
fixed=read('locked.json')
configs=[]
for r in fixed.values():
 for name,entry in r['records'].items():
  if name not in ['nli','v2']:configs.append((name,entry['epoch']))
for name,epoch in sorted(set(configs)):
 out=Path(name,f'full{epoch}.json')
 if out.is_file() and len(read(out))==1265 and sha(Path(name,f'epoch{epoch}','adapter_model.safetensors'))==read(Path(name,f'reload{epoch}.json'))['adapter']:continue
 print('verify',name,epoch,flush=True)
 subprocess.run([sys.executable,'-B','solo_train.py',name,str(epoch)],check=True)
print('all selected weights verified')
