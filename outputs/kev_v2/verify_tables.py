"""Independent recomputation of the tables and final file integrity checks."""
from prepare_round import *
from math import isclose
from zipfile import ZipFile
K=Path.cwd();S=K.parent/'cross_all/scores'
def percentage(v):
 return f'{100*float(v):.2f}%'if v not in [None,'']else ''
def check():
 for manifest in ['freeze_audit.json','results_manifest.json']:
  for p,h in read(manifest).items():assert sha(p.replace(chr(92), '/'))==h,p
 cm={(r['dimension'],r['group']):r for r in csvrows(S/'groups.csv')}
 metric={(x['split'],x['method']):x for x in csvrows('metrics.csv')}
 gm={(x['split'],x['group'],x['method']):x for x in csvrows('groups.csv')if x['dimension']=='book'}
 detail=csvrows('details.csv')
 ext=[x for x in detail if x['split']!='test'];assert len(ext)==841 and len(detail)==1054
 assert len({x['key']for x in detail})==len(detail)
 se={x['key']:x for x in csvrows('sensitivity_rows.csv')}
 assert len(se)==len(detail) and all(int(x['guard_tight_accept'])==int(se[x['key']]['guard_retrained_strict']) for x in detail)
 rows=csvrows(S/'per_item.csv')
 assert len(rows)==len({r['id'] for r in rows})==715
 for part,genre in [('all_cross',g) for g in {x['genre']for x in rows}]+[(s,None)for s in ['external','public','all_cross','test']]:
  audit=[x for x in detail if ((x['split']!='test'if part=='all_cross' else x['split']==part) and (genre is None or x['book']==genre))]
  for m in [n[:-7]for n in detail[0]if n.endswith('_accept')]:
   r=gm[part,genre,m] if genre else metric[part,m]
   y={x['key']for x in audit if x['vote']=='Y'}
   neg={x['key']for x in audit if x['vote']=='N'}
   passed={x['key']for x in audit if x[m+'_accept']=='1'}
   tp=len(y&passed);fp=len(neg&passed)
   assert (tp,fp,len(y)-tp,len(neg)-fp)==tuple(int(r[k])for k in ['tp','fp','fn','tn'])
   assert isclose(float(r['f1']),2*tp/(len(y)+tp+fp))
 output=[]
 for d,g,ex in [('overall','all',1050),('partition','generalization',200),('partition','public',515)]+[('genre',r['genre'],int(r['expected']))for r in csvrows(S/'coverage.csv')]:
  which={'generalization':'external','public':'public'}.get(g,'all_cross')
  z=cm.get((d,g),{});n=int(z.get('n',0));pp={k:gm.get((which,g,k),{})if d=='genre' else metric[which,k]for k in ['nli','kev_v2','guard_v2','guard_tight']}
  group={'all':'已测合计','generalization':'原跨来源留出','public':'公开补充'}.get(g,g)
  t={'分组维度':{'overall':'总体','partition':'分区','genre':'文体'}[d],'组别':group,'目标篇数':ex,'已测篇数':n,'尚未测篇数':ex-n}
  for key,title in [('overall_f1','严格整体F1'),('overall_low','整体F1区间下限'),('overall_high','整体F1区间上限'),('person_f1','人物F1'),('activity_name_f1','名称F1'),('edge_only_f1','相邻边F1'),('time_f1','时间F1')]:
   t[title]=percentage(z.get(key))
  for key,title in [('invalid','格式无效'),('nonempty','参考非空'),('nonempty_missed','有效空链漏抽'),('gold_empty','参考为空'),('empty_false_positive','误报')]:t[title]=z.get(key)
  for key,title in [('n','异名候选'),('yn','共识对'),('pos','正例'),('neg','负例'),('wrong_pair_n','上游错配')]:t[title]=pp['nli'].get(key)
  for m,display in [('nli','单向NLI'),('kev_v2','重训Kev'),('guard_v2','重训联合'),('guard_tight','严格联合探索')]:
   for key,title in [('f1','接受F1'),('fpr','误收率'),('frr','误拒率'),('fp','误收对数'),('tp','正确接受对数'),('wrong_pair_accept','放行错配数')]:
    val=pp[m].get(key);t[display+title]=percentage(val)if key in ['f1','fpr','frr']else val
  output.append(t)
  if n:
   subset=[r for r in rows if d=='overall' or r[d]==g]
   assert len(subset)==n and isclose(float(z['overall_f1']),2*sum(int(r['overall_tp'])for r in subset)/sum(int(r['overall_predicted'])+int(r['overall_gold']) for r in subset))
 csvout(K.parent/'分文体与分区对照.csv',output)
 print('Reproduced 715 strict scores in aggregate, checked paired metrics across genres and partitions for 1054 candidate pairs, manifests verified.')
if __name__=='__main__':check()
