"""Supplementary, separately frozen head-only evaluation. The primary selection is unchanged."""
from score_solo import *
def main():
 for path,h in read('head/evidence.json')['sha'].items():assert sha(path)==h,path
 lock=read('locked.json');addon=read('head/locked.json');allsets=tests();summary=[];ci=[];groups=[]
 detail={r['key']:r for r in csvrows('details.csv')};heads={}
 for budget,e in addon.items():
  rec={**lock[budget]['records'],'head':e}
  raw={m:forward(m,r['epoch'])for m,r in rec.items()}
  for split,rows in allsets.items():
   preds={m:{x['key']for x in rows if raw[m][x['key']]>=r['threshold']}for m,r in rec.items()}
   ci.extend(dict(budget=budget,**r)for r in compare(split,rows,preds)if r['method']=='head')
   d=discrimination(split,rows,{k:raw[k]for k in ['nli','v2','head']})['head']
   item=dict(budget=budget,step=e['epoch'],threshold=e['threshold'],split=split,**metrics(rows,raw['head'],e['threshold']),**d)
   summary.append(item)
   if split=='all_cross':
    print(budget,item,flush=True)
    for group in sorted(set(x['book']for x in rows)):
     groups.append(dict(budget=budget,genre=group,**metrics([r for r in rows if r['book']==group],raw['head'],e['threshold'])))
   if split!='all_cross':
    column='head'if budget=='main'else 'head_tight'
    for r in rows:
     k=r['key'];row=detail[k]
     row[column+'_score']=raw['head'][k];row[column+'_threshold']=e['threshold'];row[column+'_accept']=int(k in preds['head'])
 csvout('head/metrics.csv',summary);csvout('head/paired.csv',ci);csvout('head/groups.csv',groups);csvout('head/all_scores.csv',list(detail.values()))
if __name__=='__main__':main()
