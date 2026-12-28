"""Package a private research copy with the public dataset and only the required cached artifacts."""
from pathlib import Path
import zipfile,hashlib,os
base=Path(__file__).resolve().parent
os.chdir(base);root=base.parent
out=base/'Kev二轮优化与SFT分文体评估.zip'
items=set()
for d in ('kev_v2','cross_all','sft_cross_genre'):
 for p in Path(d).rglob('*'):
  s=p.as_posix()
  if not p.is_file() or any(n in s.lower() for n in ['__pycache__','restricted','_335','scores_progress','source.tar','supplemental_850','all_1050','review_progress','input_audit.json','create_infer.py','key_file','password']):continue
  if d=='sft_cross_genre' and p.name in ['review.html','make_view.py']:continue
  if d=='cross_all' and ('/scores/' in s or p.name=='review.html'):
   assert 'public_only' in Path('cross_all/scores/summary.json').read_text(encoding='utf8')
  items.add(p)
for file in ['per_candidate.csv','locked.json','replay.py','data/real.jsonl','data/kev_train.jsonl','data/train_pairs.jsonl','data/eval_inputs.jsonl','runs/kev/e1.json','runs/kev/e2.json','runs/deberta/nli.json','resources/kev_model.py','resources/kev_api.py','resources/LICENSE','resources/kev.json','resources/qwen.json','resources/kev_data.py','resources/kev_checkpoint.py']:
 items.add(Path('kev_pilot')/file)
for name in ['pairs.json','qwen.json','base.json','qwen.py']:items.add(Path('semantic_methods_4b_2173ed7_20261223')/name)
items.update([Path('make_round2.py'),Path('分文体与分区对照.csv')])
files={p:'outputs/'+p.as_posix()for p in items}
pdf=root/'output/pdf/Kev二轮优化与SFT分文体评估.pdf';files[pdf]='output/pdf/'+pdf.name
with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=4)as f:
 sums=[]
 for p,name in sorted(files.items()):
  data=p.read_bytes();f.writestr(name,data);sums.append(hashlib.sha256(data).hexdigest()+'  '+name)
 f.writestr('SHA256SUMS.txt','\n'.join(sums)+'\n')
with zipfile.ZipFile(out)as f:
 assert not f.testzip()
 assert all(k in f.namelist() for k in ['outputs/kev_v2/review.html','outputs/cross_all/review.html','outputs/分文体与分区对照.csv','outputs/kev_v2/run/epoch1/head.pt','outputs/kev_v2/run/epoch2/adapter_model.safetensors'])
 assert sum(x.endswith('adapter_model.safetensors')for x in f.namelist())==2
 print('OK',len(f.namelist()),out,out.stat().st_size)
print('SHA-256',hashlib.sha256(out.read_bytes()).hexdigest())
