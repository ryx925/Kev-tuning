from pathlib import Path
import urllib.request as u,concurrent.futures as cf, time, hashlib,json,os,shutil
os.chdir(Path(__file__).resolve().parent/'resources')
def fetch(job):
 key,mod,rev,v,start,end=job
 name=v['rfilename']; p=Path(key)/name; dest=p if start==0 and end==v['size'] else Path(str(p)+'.'+str(start))
 if dest.exists() and dest.stat().st_size==end-start:return
 for trial in range(6):
  url=f'https://huggingface.co/{mod}/resolve/{rev}/{name}'
  if trial%3==1 and key=='qwen':url='https://www.modelscope.cn/models/'+mod+'/resolve/master/'+name
  if trial%3==2:url=f'https://huggingface.co/{mod}/resolve/main/{name}?download=true'
  try:
   h={'Accept-Encoding':'identity','User-Agent':'huggingface_hub/1.32.0'}
   if dest!=p:h['Range']=f'bytes={start}-{end-1}'
   with u.urlopen(u.Request(url,headers=h),timeout=55) as res:
    if dest!=p:assert res.headers.get('Content-Range')==f"bytes {start}-{end-1}/{v['size']}",str(res.headers.get('Content-Range'))
    d=res.read(end-start+1)
    assert len(d)==end-start,len(d)
    dest.write_bytes(d)
    print(time.strftime('%H:%M:%S'),dest,flush=True)
    return
  except Exception as e:print('failed',dest,trial,str(e)[:90],flush=True);time.sleep(1)
 raise ValueError(str(dest))
def valid(p,v):
 if not p.is_file() or p.stat().st_size!=v['size']:return False
 if v.get('lfs'):
  with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()==v['lfs']['sha256']
 return hashlib.sha1(f"blob {v['size']}\0".encode()+p.read_bytes()).hexdigest()==v['blobId']
if __name__=='__main__':
 jobs=[];files=[];chunk=16*1024**2
 for key in ['kev','qwen']:
  js=json.loads(Path(key+'.json').read_bytes());Path(key).mkdir(exist_ok=True)
  for v in js['siblings']:
   if v['rfilename'].endswith(('.json','.safetensors','.pt','.txt')) and v['rfilename']!='result.json':
    p=Path(key)/v['rfilename'];files.append((p,v))
    if not valid(p,v): jobs.extend((key,js['id'],js['sha'],v,i,min(i+chunk,v['size'])) for i in range(0,v['size'],chunk))
 with cf.ThreadPoolExecutor(6) as pool:
  list(pool.map(fetch,sorted(jobs,key=lambda t:t[3]['size'])))
 for p,v in files:
  if not valid(p,v) and v['size']>chunk:
   with p.open('wb') as f:
    for i in range(0,v['size'],chunk):f.write(Path(str(p)+'.'+str(i)).read_bytes())
  assert valid(p,v),p
  print('verified',p)
  if v['size']>chunk:
   for i in range(0,v['size'],chunk):Path(str(p)+'.'+str(i)).unlink(missing_ok=True)
