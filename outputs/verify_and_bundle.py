from pathlib import Path
import csv,hashlib,json,zipfile,os,math
from pypdf import PdfReader
os.chdir(Path(__file__).resolve().parent)
k=Path('kev_pilot');s=Path('sft_cross_genre')
pdf=Path('../output/pdf/Kev微调与SFT跨来源泛化实验.pdf')
def rows(p):return [json.loads(x) for x in p.read_bytes().splitlines()]
def table(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
doc=PdfReader(pdf);assert len(doc.pages)==5
texts=[p.extract_text() for p in doc.pages]
for i,word in enumerate(['误收','33.52%','19.96%','X0102','0.9999995231628418']):assert word in texts[i],(i,word)
test=table(k/'per_candidate.csv');assert len(test)==424
reload=rows(k/'reloaded.jsonl')
assert len(reload)==520 and all(x['p']==read(k/'runs/kev/e2.json')[x['key']] for x in reload)
assert len(rows(k/'data/train_pairs.jsonl'))==512
metrics={r['method']:r for r in table(k/'metrics.csv') if r['group']=='test'}
for method,r in metrics.items():
 a=[x for x in test if x['split']=='test' and x['vote'] in ('Y','N')]
 assert len(a)==121
 for tag,typ,allowed in [('tp','Y','1'),('fn','Y','0'),('tn','N','0'),('fp','N','1')]:
  assert sum(x['vote']==typ and x[method+'_accept']==allowed for x in a)==int(r[tag])
 assert f"{float(r['frr'])*100:.1f}%" in texts[0] and f"{float(r['fpr'])*100:.1f}%" in texts[0]
rp=table(k/'replay.csv')
for x in rp:
 if x['metric']=='overall' and x['source']=='all':assert math.isclose(float(x['f1']),2*int(x['tp'])/(int(x['predicted'])+int(x['gold'])))
ps=rows(s/'predictions.jsonl');assert len(ps)==200 and [x['id'] for x in ps]==read(s/'inference_config.json')['order']
assert sha(s/'predictions.jsonl')==read(s/'scores/audit.json')['predictions_sha256']
sc=rows(s/'scores/scores.jsonl');assert len(sc)==200 and len({x['id'] for x in sc})==200
for m in table(s/'scores/metrics.csv'):
 if m['dimension']=='overall':
  count=[sum(x['metrics'][m['metric']][z] for x in sc) for z in ['tp','predicted','gold']]
  assert math.isclose(float(m['f1']),2*count[0]/sum(count[1:]))
for g in table(s/'scores/groups.csv'):
 if g['dimension']=='genre':assert f"{float(g['overall_f1'])*100:.2f}%" in texts[2]
assert len(table(s/'scores/edge_diagnosis.csv'))==652
print('Verified two experiments, model reload, report and six genres')
files=[p for p in s.rglob('*') if p.is_file() and '__pycache__' not in p.parts]
files.extend([p for p in k.iterdir() if p.is_file() and p.name not in ['download.log','speed.log','speed.py']])
files.extend(p for p in (k/'data').glob('*') if p.is_file())
files.extend(p for p in (k/'resources').glob('*') if p.name in ['kev_model.py','kev_api.py','kev.json','qwen.json','LICENSE','kev.md'])
files.extend(p for p in (k/'runs').glob('*/*.json') if p.name!='nli_orig.json')
files.extend(p for p in (k/'runs/kev/epoch2').glob('*') if p.is_file())
files.extend([Path('make_report.py'),Path('verify_and_bundle.py')])
assert len(set(files))==len(files)
archive=Path('Kev_SFT_实验包.zip')
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
 manifest={}
 for p in sorted(files+[pdf]):
  name=p.as_posix() if p!=pdf else p.name
  assert not name.startswith(('/','..'))
  z.write(p,name)
  manifest[name]=sha(p)
 z.writestr('SHA256SUMS.txt',''.join(f'{v}  {name}\n' for name,v in manifest.items()))
 z.writestr('打开说明.txt','先打开 PDF 查看结论。两个子目录中的 review.html 均可离线双击，查看逐条预测、证据和评分。README.md 记录方法和复现命令。\n包内含选定 Kev 第 2 轮 LoRA 和指针头，未打包大型基座、其他对照权重、原始工程及 WSL 训练快照。浏览结果不需要训练环境。重跑脚本请在原 RYX 项目的目录结构下使用。数据来源和授权见 sft_cross_genre/input/sources，研究用。')
with zipfile.ZipFile(archive) as z:
 assert z.testzip() is None
 assert all(hashlib.sha256(z.read(q)).hexdigest()==v for q,v in manifest.items())
print('ZIP OK',archive.resolve(),archive.stat().st_size,len(files))

