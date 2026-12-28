from select_dev import *
def pct(v):return f'{float(v):.2%}' if v not in ('',None) else ''
def pp(v):return f'{float(v):+.2f}'if v not in ('',None) else ''
def main():
 fixed=read('locked.json');metrics_all=csvrows('metrics.csv');cp=csvrows('paired.csv');rows=csvrows('details.csv')
 genres=csvrows('groups.csv');sft=csvrows('SFT泛化汇总.csv')
 assert len(rows)==len(set(x['key']for x in rows))==1054
 for p,h in read('metrics_hashes.json').items():assert sha(p)==h
 labels={'main':'常规','tight':'严格','mid':'中间'}
 parts={'all_cross':'公开合并','public':'公开补充','external':'原泛化测试','test':'历史测试'}
 names={'old':'早期单模型','loss':'原数据加难例损失','nli':'单向 NLI','E0':'上轮纯 Kev','E1':'扩充数据加旧损失','C':'短程对照，SFT 0%','E2':'动态难例','E4':'对比损失','E6':'双次随机失活','E7':'组合'}
 for i in (5,10,20):names[f'E3_{i}']=f'高分负例前 {i}%'
 for i in (30,50,70,100):names[f'E5_{i}']=f'SFT 候选 {i}%'
 for n in fixed['main']['records']:
  if n.startswith('repeat_'):names[n]='换种子复验 '+n[7:]
 summary=[];by_group=[];hits=[];counter=Counter()
 base=next(r for r in metrics_all if r['method']=='nli' and r['budget']=='main'and r['split']=='all_cross')
 assert int(base['tp'])==81 and int(base['fp'])==11
 for preset in ['main','mid','tight']:
  w=fixed[preset];ch=w['choice'];vk=w['records'][ch];print('Winner',preset,ch,vk['step'])
  for r in metrics_all:
   if r['budget']!=preset:continue
   n=r['method'];v=w['records'][n];part=r['split'];cnt=Counter()
   model=n if preset=='main'else n+'_'+preset
   for x in rows:
    if not ((part=='all_cross' and x['split']!='test')or x['split']==part):continue
    ok=int(x[model+'_accept']);assert (float(x[model+'_score'])>=float(r['threshold']))==bool(ok)
    cnt[x['vote'],ok]+=1
   counts=[cnt['Y',1],cnt['N',1],cnt['Y',0],cnt['N',0],cnt['X',1]]
   assert counts==[int(r[k])for k in ['tp','fp','fn','tn','wrong']]
   assert int(r['accepted'])==sum(a*b for (_,a),b in cnt.items())
   if part=='all_cross':
    assert int(r['yn'])==562 and int(r['wrong_n'])==223
    counter[preset]+=1
   ci=next((x for x in cp if x['method']==n and x['baseline']=='nli'and x['metric']=='f1'and x['budget']==preset and x['split']==part),{})
   row=dict(分区=parts[part],验证档位=labels[preset],编号=n,实验=names[n],验证选中='是' if n==ch else '',训练轮或步=r['step'],判定阈值=r['threshold'],验证正确接受=v['tp'],验证误收=v['fp'],验证放行错配=v['wrong'],共识数=r['yn'],正确接受=r['tp'],误收=r['fp'],误拒=r['fn'],正确拒绝=r['tn'],F1=pct(r['f1']),精确率=pct(r['precision']),召回率=pct(r['recall']),误收率=pct(r['fpr']),误拒率=pct(r['frr']),错配放行数=r['wrong'],错配总数=r['wrong_n'],错配放行率=pct(r['wrong_rate']),不确定放行数=r['uncertain'],AUC=pct(r['auc']),较同档NLI变化百分点=pp(r['delta_vs_nli_pp']),配对下界=pp(ci.get('lo_pp')),配对上界=pp(ci.get('hi_pp')),较同档E0变化百分点=pp(r['delta_vs_E0_pp']),对固定NLI两项目标=('达到' if r['goal']=='1' else '未达到')if part=='all_cross'else '')
   summary.append(row)
   if n==ch and part=='all_cross':print(row)
  for p in ['all_cross','external','public','test']:
   for g in [x for x in genres if x['split']==p and x['budget']==preset and x['dimension']=='book']:
    n=g['method']
    by_group.append(dict(分区=parts[p],文体或历史来源=g['group'],验证档位=labels[preset],实验=n,验证选中='是'if n==ch else '',异名对=g['n'],共识数=g['yn'],正例=g['pos'],负例=g['neg'],正确接受=g['tp'],误收=g['fp'],误拒=g['fn'],正确拒绝=g['tn'],F1=pct(g['f1']),精确率=pct(g['precision']),召回率=pct(g['recall']),误收率=pct(g['fpr']),错配放行数=g['wrong'],错配总数=g['wrong_n']))
 for tag in labels:assert counter[tag]==len(fixed[tag]['records'])
 order=list(parts)
 summary.sort(key=lambda x:(list(parts.values()).index(x['分区']),list(labels.values()).index(x['验证档位'])))
 csvout('Kev实验汇总.csv',summary);csvout('Kev分文体结果.csv',by_group)
 for r in summary:
  if r['分区']=='公开合并' and r['验证档位']=='常规':print(r['编号'],r['F1'],r['误收率'],r['AUC'])
if __name__=='__main__':main()
