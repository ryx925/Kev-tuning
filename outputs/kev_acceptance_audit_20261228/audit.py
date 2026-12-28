"""Rebuild acceptance confusion matrices from raw vote files and cached decisions.
Run with Python 3.10+ inside the original project (no model inference).
"""
from pathlib import Path
import csv,json,math
from collections import Counter
out=Path(__file__).resolve().parent
v=out.parent/'kev_v2'
p=out.parent/'kev_pilot'/'data'
def csvread(path):
 with path.open(encoding='utf-8-sig',newline='') as src:return list(csv.DictReader(src))
def lines(path):return path.read_text(encoding='utf-8-sig').splitlines()
def jsonl(path):return [json.loads(s) for s in lines(path) if s.strip()]
def load(path):return json.loads(path.read_bytes())
def table(name,rows):
 with (out/name).open('w',encoding='utf-8-sig',newline='') as target:
  writer=csv.DictWriter(target,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
def asdict(values):
 values=list(values)
 assert len(values)==len(dict(values))
 return dict(values)
votes={}
a=asdict((int(i),label) for s in lines(p/'rater_a.txt') if s.strip() for i,label in [s.split()])
b=asdict((int(i),s.split()[0]) for s in lines(p/'rater_b.txt') if s.strip() for i in s.split()[1:])
def store(items,a,b):
 for x in items:
  k=x['key'];n=int(x['no'])
  assert k not in votes and a[n] in 'YNUX' and b[n] in 'YNUX'
  votes[k]=(x,a[n],b[n])
store([x for x in jsonl(p/'real.jsonl') if x['split']=='test'],a,b)
for pref,path in [('vote','external'),('public','public_pairs')]:
 a,b=[asdict((int(x['no']),x['vote'].strip())for x in csvread(v/f'{pref}_{side}.csv')) for side in 'ab']
 store(jsonl(v/(path+'.jsonl')),a,b)
records=csvread(v/'details.csv')
assert len(votes)==len(records)==len({x['key']for x in records})==1054
summary={(r['split'],r['method']):r for r in csvread(v/'metrics.csv')}
methods={'nli':'NLI','kev_v2':'单独 KEV','guard_v2':'联合'}
thresholds=load(v/'frozen_v2.json')
kev={**load(v/'run/e1.json'),**load(v/'pub_e1.json')}
assert thresholds['kev_v2']['epoch']==1
# Retrieve the two frozen directions, separately from the vote files.
old=out.parent/'semantic_methods_4b_2173ed7_20261223'
pairs=load(old/'pairs.json')
qwen={'/'.join(str(x[c]) for c in ['id','pi','gi','i','j']):q for x,q in zip(pairs,load(old/'qwen.json')['scores'],strict=True)if x['split']=='test'}
qwen.update(load(v/'ext_qwen.json'));qwen.update(load(v/'pub_qwen.json'))
nli={**load(p.parent/'runs/deberta/nli.json'),**{k:val[0] for pref in ['ext','pub'] for k,val in load(v/(pref+'_nli.json')).items()}}
evidence=[];stats=[]
for r in records:
 key=r['key'];x,a,b=votes[key]
 assert all(x[c]==r[c] for c in ['id','split','g','p','actor'])
 y=a if a==b else 'D'
 assert (a,b,y)==(r['a'],r['b'],r['vote'])
 direct=kev[key]>=thresholds['kev_v2']['threshold']
 pred={'nli':nli[key]>=thresholds['nli']['threshold'],'kev_v2':direct,'guard_v2':direct and min(qwen[key])>=.5}
 for m,d in pred.items():assert int(d)==int(r[m+'_accept'])
 def label(d):return {'Y':'TP' if d else 'FN','N':'FP' if d else 'TN'}.get(y,'不计入')
 evidence.append({'分区':{'test':'原测试 261','public':'泛化补充 515','external':'泛化留出 200'}[r['split']],'编号':key,'人物':r['actor'],'参考名称':r['g'],'4B预测':r['p'],'复核A':a,'复核B':b,'共识':y,**{cn+'判定':'接受' if pred[m] else '拒绝' for m,cn in methods.items()},**{cn+'接受F1归类':label(pred[m]) for m,cn in methods.items()},'理由A（如有）':r['reason_a'],'理由B（如有）':r['reason_b']})
for split,name in [('test','原测试 261'),('all_cross','泛化 715')]:
 ds=[x for x in evidence if (x['分区']=='原测试 261')==(split=='test')]
 for method,cn in methods.items():
  c=Counter((x['共识'],x[cn+'判定']=='接受') for x in ds)
  tp,fp,fn,tn=c['Y',True],c['N',True],c['Y',False],c['N',False]
  xfp=c['X',True];ufp=c['D',True]+c['U',True]
  accepted=tp+fp+xfp+ufp
  raw=summary[split,method]
  for k,t in dict(tp=tp,fp=fp,fn=fn,tn=tn,wrong_pair_accept=xfp,uncertain_accept=ufp,accepted=accepted).items():assert int(raw[k])==t
  def f1(extra):return 2*tp/(2*tp+fp+fn+extra)
  assert math.isclose(f1(0),float(raw['f1']),abs_tol=1e-13)
  def pct(q):return f'{q:.2%}'
  row={'数据集':name,'方法':cn,'候选总数':len(ds),'共识Y或N':tp+fp+fn+tn,'共识Y且接受TP':tp,'共识N却接受FP':fp,'共识Y却拒绝FN':fn,'共识N且拒绝TN':tn,'另接受错配X':xfp,'另接受分歧或存疑D或U':ufp,'全部接受':accepted,'共识精确率':pct(tp/(tp+fp)),'共识召回率':pct(tp/(tp+fn)),'共识接受F1':pct(f1(0)),'错配X也按负例的F1':pct(f1(xfp)),'除双票Y外全按负例的F1（假设）':pct(f1(xfp+ufp)),'全部接受中双票Y比例':pct(tp/accepted)}
  print(list(row.values()))
  stats.append(row)
unsupported=[r for r in evidence if r['单独 KEV判定']=='接受' and r['共识']!='Y']
unsupported.sort(key=lambda r:(r['分区']!='原测试 261',r['联合判定']!='接受',r['共识']!='N'))
table('接受F1对照.csv',stats)
table('KEV接受但未获双票认可.csv',unsupported)
table('全部1054对判定及归类.csv',evidence)
print('unsupported',len(unsupported), 'verified',len(evidence))
