from pathlib import Path
import hashlib,os,json,zipfile
os.chdir(Path(__file__).resolve().parent)
base=Path('kev_next')
def gather():
 include=set()
 for p in base.rglob('*'):
  if not p.is_file()or '__pycache__' in p.parts or 'revisions' in p.parts:continue
  if p.name in ['inputs_cache.pt','cli_demo_input.jsonl'] or p.suffix=='.tmp':continue
  if p.suffix in ('.pt','.safetensors')and not ('export'in p.parts or 'runs'in p.parts or 'E1'in p.parts):continue
  if any(v.startswith('epoch') for v in p.parts) and 'export' not in p.parts and 'E1' not in p.parts:continue
  if 'epoch2'in p.parts:continue
  include.add(p)
 for n in ('public_a.csv','public_b.csv','public_pairs.jsonl','external.jsonl','vote_a.csv','vote_b.csv','v2_train.jsonl','v2_sources.jsonl','run/e1.json','run/e2.json','run/log.json','pub_e1.json','pub_e2.json','ext_nli.json','pub_nli.json'):
  include.add(Path('kev_v2')/n)
 for n in ('runs/deberta/nli.json','data/real.jsonl','per_candidate.csv','resources/LICENSE','resources/kev.json','resources/qwen.json'):
  include.add(Path('kev_pilot')/n)
 include.update(p for p in Path('cross_all/input/sources').glob('*')if p.is_file())
 for n in ('expanded.jsonl','expanded_sources.jsonl','loss/e1.json','loss/e2.json','loss/full1.json','loss/full2.json','loss/reload1.json','loss/reload2.json','hard/e1.json','hard/full1.json','hard/reload1.json','hard/log.json','loss/log.json'):
  include.add(Path('kev_solo')/n)
 for d in ('hard/epoch1','loss/epoch1','loss/epoch2'):
  for name in ('adapter_model.safetensors','head.pt','adapter_config.json'):
   include.add(Path('kev_solo')/d/name)
 for n in ('scores/per_item.csv','scores/groups.csv','scores/metrics.csv','scores/coverage.csv','config_public.json'):
  include.add(Path('cross_all')/n)
 for n in ('sft_cross_genre/scores/per_item.csv','cross_all/scores/summary.json','cross_all/README.md','cross_all/review.html','kev_pilot/resources/pyproject.toml','make_next.py','pack_next.py','kev_pilot/replay.py'):include.add(Path(n))
 include.update(Path('kev_pilot/resources').glob('*.py'))
 files={p:'outputs/'+p.as_posix()for p in include}
 pdf=Path('../output/pdf/Kev单模型续训与SFT泛化实验.pdf')
 files[pdf]='output/pdf/'+pdf.name
 return files
def main():
 files=gather();out=Path('Kev单模型续训与SFT泛化实验.zip')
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
  for preset in ['main','tight','mid','E8']:
   prefix='outputs/kev_next/export/'+preset+'/'
   for item in ('model.json','judge.py','adapter/head.pt','adapter/adapter_model.safetensors','example.jsonl','verification.json'):assert prefix+item in f.namelist()
   assert json.loads(f.read(prefix+'verification.json'))['mismatches']==0
   model=json.loads(f.read(prefix+'model.json'))
   for name,h in model['sha'].items():assert hashlib.sha256(f.read(prefix+name)).hexdigest()==h
  import posixpath
  for man in ('initial_hashes.json','locked_hashes.json','scores_hashes.json','metrics_hashes.json','E8/lock_hashes.json','E8/scores_hashes.json','calibration/manifest.json'):
   prefix='outputs/kev_next/'
   for p,h in json.loads(f.read(prefix+man)).items():
    item=posixpath.normpath(prefix+p.replace(chr(92),'/'))
    if item not in f.namelist() and '/runs/' in item and '/epoch' in item:
     run=item.split('/runs/')[1].split('/')[0]
     export={'E3_10':'main','E2':'tight','E8':'E8'}[run]
     item=prefix+'export/'+export+'/adapter/'+item.split('/')[-1]
    assert hashlib.sha256(f.read(item)).hexdigest()==h,item
  print('Verified files',len(files),'size',out.stat().st_size)
 print('SHA256',hashlib.sha256(out.read_bytes()).hexdigest())
if __name__=='__main__':main()

