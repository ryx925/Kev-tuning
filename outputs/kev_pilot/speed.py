from fetch import *
import subprocess
v=next(x for x in json.loads(Path('qwen.json').read_bytes())['siblings'] if x['rfilename'].endswith('.safetensors'))
p=Path('qwen')/v['rfilename']
url='https://www.modelscope.cn/models/Qwen/Qwen3.5-0.8B-Base/resolve/master/'+p.name
def get(i):
 dest=Path(str(p)+'.'+str(i))
 if p.exists() or dest.exists():return
 e=min(i+16777216,v['size'])
 tmp=Path(str(dest)+'.dl')
 for k in range(2):
  r=subprocess.run(['curl.exe','--max-time','85','-fsSL','-w','%{content_type} %{response_code}','-r',f'{i}-{e-1}',url,'-o',str(tmp)],capture_output=True)
  if not r.returncode and r.stdout.endswith(b'206') and tmp.stat().st_size==e-i:
   if not dest.exists() and not p.exists():tmp.replace(dest)
   else:tmp.unlink()
   print(time.strftime('%H:%M:%S'),i//16777216,flush=True);return
  print('fail',i,r.stderr[:60],flush=True)
with cf.ThreadPoolExecutor(8) as pool:list(pool.map(get,reversed(range(0,v['size'],16777216))))
