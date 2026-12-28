from pathlib import Path
import sys,json,csv,os,random,collections
os.chdir(Path(__file__).resolve().parent)
sys.path.insert(0,str(Path('../../RL-test/sft/code/src').resolve()))
from trip_chain.evaluation import adjacent as a
def rows(f):return [json.loads(l) for l in f.read_bytes().splitlines()]
def extract():
 home=Path('../sft_cross_genre')
 md={r['id']:r for r in csv.DictReader((home/'input/generalization/index.csv').open(encoding='utf-8-sig'))}
 preds={r['id']:r for r in rows(home/'predictions.jsonl')}
 out=[]
 for r in rows(home/'input/generalization/test.jsonl'):
  k=r['id'];raw=preds[k]['raw_output']
  if not a.compare_adjacent(raw,{'chains':r['chains']})['json_valid']:continue
  pc=json.loads(raw)['chains'];gc=r['chains']
  for pi,gi in a.person_map(pc,gc,True)[0].items():
   pn=pc[pi]['nodes'];gn=gc[gi]['nodes']
   for i,(_,j) in a.node_map(pn,gn).items():
    g=gn[j]['activity_name'].strip();p=pn[i]['activity_name'].strip()
    if a.norm(g)==a.norm(p):continue
    out.append(dict(key=f'ext/{k}/{pi}/{gi}/{i}/{j}',id=k,pi=pi,gi=gi,i=i,j=j,actor=gc[gi]['person']['person_name'],p=p,g=g,split='external',source=md[k]['source_code'],group=k,book=md[k]['genre']))
 random.Random(3382).shuffle(out)
 for i,x in enumerate(out,1):x['no']=i
 print(len(out),collections.Counter(x['book'] for x in out))
 Path('external.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in out),encoding='utf8')
if __name__=='__main__':extract()
