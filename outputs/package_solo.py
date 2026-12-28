from pathlib import Path
import hashlib,os,json,zipfile
os.chdir(Path(__file__).resolve().parent)
base=Path('kev_solo')
def gather():
 include=set()
 for p in base.rglob('*'):
  if not p.is_file()or '__pycache__' in p.parts or 'revisions' in p.parts:continue
  if p.name in ['loss.log','restore_training_snapshot.py','cli_demo_input.jsonl']:continue
  if p.suffix in ('.pt','.safetensors')and'export'not in p.parts:continue
  if any(v.startswith('epoch') for v in p.parts)and'export'not in p.parts:continue
  include.add(p)
 for n in ('public_a.csv','public_b.csv','public_pairs.jsonl','external.jsonl','vote_a.csv','vote_b.csv','v2_train.jsonl','v2_sources.jsonl','run/e1.json','run/e2.json','run/log.json','pub_e1.json','pub_e2.json','ext_nli.json','pub_nli.json'):
  include.add(Path('kev_v2')/n)
 for n in ('runs/deberta/nli.json','data/real.jsonl','per_candidate.csv','resources/LICENSE','resources/kev.json','resources/qwen.json'):
  include.add(Path('kev_pilot')/n)
 include.update(p for p in Path('cross_all/input/sources').glob('*')if p.is_file())
 include.add(Path('make_solo.py'))
 files={p:'outputs/'+p.as_posix()for p in include}
 pdf=Path('../output/pdf/Kev单模型微调与损失消融.pdf')
 files[pdf]='output/pdf/'+pdf.name
 return files
def main():
 files=gather();out=Path('Kev单模型微调与损失消融.zip')
 assert all('restricted' not in s and '335.'not in s and 'qwen_pair'not in s for s in files.values())
 with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3)as f:
  sums=[]
  for p,n in sorted(files.items()):
   d=p.read_bytes()
   f.writestr(n,d)
   sums.append(hashlib.sha256(d).hexdigest()+'  '+n)
  f.writestr('SHA256SUMS.txt','\n'.join(sums)+'\n')
 with zipfile.ZipFile(out)as f:
  for l in f.read('SHA256SUMS.txt').decode().splitlines():
   h,n=l.split('  ',1);assert hashlib.sha256(f.read(n)).hexdigest()==h
  for preset in ['main','tight','head_main','head_tight']:
   prefix='outputs/kev_solo/export/'+preset+'/'
   for item in ('model.json','judge.py','adapter/head.pt','adapter/adapter_model.safetensors','example.jsonl','verification.json'):assert prefix+item in f.namelist()
   assert json.loads(f.read(prefix+'verification.json'))['mismatches']==0
  print('Verified files',len(files),'size',out.stat().st_size)
 print('SHA256',hashlib.sha256(out.read_bytes()).hexdigest())
if __name__=='__main__':main()

