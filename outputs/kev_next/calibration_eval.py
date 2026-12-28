from score_next import *
def main():
 root=Path('calibration');cut=read(root/'cut.json')
 for k,v in read(root/'manifest.json').items():assert sha(k)==v
 fixed=read('locked.json')['main']['records']
 pred={n:forward(n,fixed[n]['step'])for n in ['nli','E0','E3_10']}
 allmetrics=[];groups=[];cis=[]
 for sp,rs in tests().items():
  accepts={}
  for n,s in pred.items():
   t=cut[n]['cut'] if n in cut else fixed[n]['threshold']
   accepts[n]={x['key']for x in rs if s[x['key']]>=t}
   r=dict(split=sp,method=n,threshold=t,**metrics(rs,s,t))
   allmetrics.append(r)
   if sp=='all_cross':print(n,t,r['tp'],r['fp'],r['f1'],r['fpr'])
   for g in sorted({x['book']for x in rs}):groups.append(dict(split=sp,method=n,group=g,**metrics([x for x in rs if x['book']==g],s,t)))
  for n in ['C','E1']:accepts[n]={x['key']for x in rs if forward_cache[n][x['key']]>=fixed[n]['threshold']}
  cis.extend([r for r in compare(sp,rs,accepts)if r['method']in ('E3_10','E0') and r['baseline']in ('nli','E0')])
 csvout(root/'metrics.csv',allmetrics);csvout(root/'groups.csv',groups);csvout(root/'paired.csv',cis)
 older=csvrows('details.csv');updates={x['key']:x for x in csvrows('E8/details.csv')}
 cuts=read('E8/locked.json')
 for x in older:
  y=updates[x['key']]
  for m in ['E8','E8_repeat']:
   for suffix in ['_score','_accept']:x[m+suffix]=y[m+suffix]
   x[m+'_threshold']=cuts[m]['midpoint']['threshold']
  for n in ['E0','E3_10']:
   t=cut[n]['cut'];x[n+'_cal_threshold']=t;x[n+'_cal_score']=x[n+'_score'];x[n+'_cal_accept']=int(float(x[n+'_score'])>=t)
 csvout('all_details.csv',older)
if __name__=='__main__':
 forward_cache={n:forward(n,read('locked.json')['main']['records'][n]['step'])for n in ['C','E1']}
 main()
