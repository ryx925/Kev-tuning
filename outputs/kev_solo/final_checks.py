from solo_common import *
from math import isclose
method_names={'nli':'单向 NLI','v2':'上轮纯 Kev','loss':'只换损失','hard':'新损失与难例','layers':'分层微调'}
def p(v):return f'{100*float(v):.2f}%'if v not in ('',None)else ''
def check():
 cfg=read('locked.json');metrics=csvrows('metrics.csv');groups=csvrows('groups.csv')
 detail=csvrows('details.csv');assert len(detail)==len(set(x['key']for x in detail))==1054
 for file in ['initial_hashes.json','locked_hashes.json','metrics_hashes.json']:
  for path,h in read(file).items():assert sha(path.replace(chr(92),"/"))==h,path
 for path,h in read('audit.json')['sha256'].items():assert sha(path)==h
 for run in read('design.json')['runs']:
  for path,h in read(f'{run}/log.json')['sha256'].items():assert sha(path.replace(chr(92),"/"))==h,path
 def recompute(r):
  part=r['split'];g=r.get('group','');dim=r.get('dimension','')
  ds0=[x for x in detail if (x['split']!='test'if part=='all_cross'else x['split']==part)and (not dim or x[dim]==g)]
  m=r['method']+('_tight' if r['budget']=='tight' else '')
  t=float(r['threshold'])
  assert t==cfg[r['budget']]['records'][r['method']]['threshold']
  assert all((float(x[m+'_score'])>=t)==bool(int(x[m+'_accept'])) for x in ds0)
  truth={c:{x['key']for x in ds0 if x['vote']==c}for c in 'YNXDU'}
  a={x['key']for x in ds0 if int(x[m+'_accept'])}
  y,n=truth['Y'],truth['N'];tp=len(y&a);fp=len(n&a);fn=len(y-a);tn=len(n-a)
  assert (len(ds0),tp,fp,fn,tn,len(a&truth['X']),len(a&(truth['D']|truth['U'])))==tuple(int(r[k])for k in ['n','tp','fp','fn','tn','wrong','uncertain'])
  if len(y)+tp+fp:assert isclose(float(r['f1']),2*tp/(len(y)+tp+fp))
  if n:assert isclose(float(r['fpr']),fp/len(n))
  if y:assert isclose(float(r['frr']),fn/len(y))
 for r in metrics+groups:recompute(r)
 assert len(metrics)==40
 coll=read('checks.json');op=read('layers/optimizer_groups.json')
 assert coll['weights']['layers1']['unchanged_tensors']['bottom12']==186
 assert op['before_freeze']==op['updated']+op['frozen']==11347456
 assert all(read('export/'+b+'/verification.json')['mismatches']==0 for b in ['main','tight'])
 ids=[x for x in detail if x['split']!='test'];assert len(ids)==841
 cross={(r['budget'],r['method']):r for r in metrics if r['split']=='all_cross'}
 assert [(int(cross['main',tag]['tp']),int(cross['main',tag]['fp']))for tag in ['nli','v2']]==[(81,11),(189,60)]
 index=[('总体','合计','all_cross'),('分区','跨来源留出','external'),('分区','公开补充','public')]+[('文体',b,'all_cross')for b in sorted({r['book']for r in ids})]+[('历史','旧测试','test')]
 chinese=[]
 for group,sub,part in index:
  for budget in ['main','tight']:
   if group=='文体':d={r['method']:r for r in groups if r['split']==part and r['budget']==budget and r['group']==sub and r['dimension']=='book'}
   else:d={r['method']:r for r in metrics if r['split']==part and r['budget']==budget}
   a=d['nli'];b=d[cfg[budget]['choice']];old=d['v2']
   row={'维度':group,'分组':sub,'验证约束':'10%'if budget=='main'else '5%','Kev方案':method_names[b['method']],'轮次':b['epoch'],'阈值':b['threshold'],'异名对':b['n'],'正例':b['pos'],'负例':b['neg'],'共识对':b['yn'],'NLI接受F1':p(a['f1']),'上轮纯Kev接受F1':p(old['f1']),'本轮纯Kev接受F1':p(b['f1']),'较NLI变化百分点':round(100*(float(b['f1'])-float(a['f1'])),3),'较上轮变化百分点':round(100*(float(b['f1'])-float(old['f1'])),3),'NLI误收率':p(a['fpr']),'上轮误收率':p(old['fpr']),'本轮误收率':p(b['fpr']),'本轮误拒率':p(b['frr']),'本轮精确率':p(b['precision']),'本轮正确接受':b['tp'],'本轮误收':b['fp'],'本轮放过错配':b['wrong'],'错配总数':b['wrong_n']}
   chinese.append(row)
 csvout('单模型分组结果.csv',chinese)
 print('Metrics and labels verified',len(detail),len(metrics),len(groups),op)
if __name__=='__main__':check()
