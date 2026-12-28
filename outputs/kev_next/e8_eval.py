from score_next import *
def compare8(split,ds,preds,rounds=10000):
 rows=[x for x in ds if x['vote'] in ['Y','N']]
 groups=sorted({x['group']for x in rows});n=len(groups)
 wt=np.random.default_rng(122827).multinomial(n,[1/n]*n,size=rounds)
 estimates={};res=[]
 for m,decisions in preds.items():
  z=np.zeros((n,4),dtype='int64')
  for x in rows:z[groups.index(x['group']),2*(x['vote']=='N')+int(x['key'] not in decisions)]+=1
  estimates[m]=bscore(wt@z),bscore(z.sum(axis=0).reshape(1,-1))
 for name,(bt,truth_) in estimates.items():
  for baseline in ['nli','E0','historical_nli','historical_E0']:
   if name==baseline:continue
   other,baseval=estimates[baseline]
   for key in bt:
    diff=(bt[key]-other[key])*100;lo,hi=np.nanquantile(diff,[.025,.975]) if np.isfinite(diff).any() else (None,None)
    res.append(dict(split=split,method=name,baseline=baseline,metric=key,groups=n,yn=len(rows),rounds=rounds,finite=int(np.isfinite(diff).sum()),delta_pp=float(truth_[key][0]-baseval[key][0])*100 if np.isfinite(truth_[key][0]-baseval[key][0]) else None,lo_pp=lo,hi_pp=hi))
 return res


def main():
 root=Path('E8');fixed=read(root/'locked.json')
 for h in ['lock_hashes','scores_hashes']:
  for p,v in read(root/(h+'.json')).items():assert sha(p)==v,p
 raw={m:forward(m,d['step'])for m,d in fixed.items()}
 base=read('locked.json')['main'];nli=base['records']['nli']['threshold'];cut=base['records']['E0']['threshold']
 sets=tests();results=[];ci=[];gs=[];details=[];cn=[]
 for sp,rs in sets.items():
  disc=discrimination(sp,rs,raw)
  for mode in ('ordinary','midpoint'):
   pred={m:{x['key']for x in rs if raw[m][x['key']]>=d[mode]['threshold']}for m,d in fixed.items()}
   pred['historical_nli']={x['key']for x in rs if raw['nli'][x['key']]>=nli}
   pred['historical_E0']={x['key']for x in rs if raw['E0'][x['key']]>=cut}
   q=compare8(sp,rs,pred)
   ci.extend([dict(policy=mode,**r)for r in q if r['method'].startswith('E8')])
   for m,r in fixed.items():
    t=r[mode]['threshold'];d=metrics(rs,raw[m],t)
    info=dict(split=sp,policy=mode,method=m,step=r['step'],threshold=t,dev_tp=r[mode]['tp'],dev_fp=r[mode]['fp'],dev_pauc=r['area'])
    results.append(dict(**info,**d,**disc[m]))
    if sp=='all_cross':
     print(mode,m,t,'tp/fp/X',d['tp'],d['fp'],d['wrong'],'F1 FPR AUC',*[round(k*100,2)for k in [d['f1'],d['fpr'],disc[m]['auc']]])
     cn.append(dict(实验=m,验证定阈规则='常规' if mode=='ordinary'else '负例边界中点',训练轮或步=r['step'],阈值=t,验证正确接受=r[mode]['tp'],验证误收=r[mode]['fp'],正确接受=d['tp'],误收=d['fp'],误拒=d['fn'],正确拒绝=d['tn'],精确率=f"{d['precision']:.2%}",召回率=f"{d['recall']:.2%}",F1=f"{d['f1']:.2%}",误收率=f"{d['fpr']:.2%}",AUC=f"{disc[m]['auc']:.2%}",比原NLI高百分点=round(100*(d['f1']-162/434),2)))
    for g in sorted({x['book']for x in rs}):gs.append(dict(**info,group=g,**metrics([x for x in rs if x['book']==g],raw[m],t)))
  if sp!='all_cross':
   for x in rs:
    details.append(dict(key=x['key'],split=sp,vote=x['vote'],book=x['book'],**{m+suffix:v for m in ['E8','E8_repeat']for suffix,v in [('_score',raw[m][x['key']]),('_accept',int(x['key']in pred[m]))]}))
 for f,r in [('metrics',results),('paired',ci),('groups',gs),('details',details),('补充实验',cn)]:csvout(root/(f+'.csv'),r)
 assert len(details)==1054
if __name__=='__main__':main()
