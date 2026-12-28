"""Post-hoc sensitivity, never refit the cutoffs, no choice of threshold from new labels."""
from evaluate_round import *
def main():
 fixed=read('frozen_v2.json');summ=[];ci=[];details=[]
 parts=truth();parts['public']=add_public()
 data={}
 for split,ds0 in parts.items():
  f=old_forward(split) if split=='test' else ext_forward() if split=='external' else pub_forward()
  raw={e:stack(f,read(f'run/e{e}.json' if split!='public' else f'pub_e{e}.json'))for e in [1,2]}
  for x in ds0:
   k=x['key'];go=min(f[k][1])>=.5
   def accept(name):
    r=fixed[name];return raw[r['epoch'] or 1][r['formula']][k]>=r['threshold']
   data[k]=dict(nli=accept('nli'),nli_both=accept('nli_both'),guard=go and accept('kev1'),guard_v2=go and accept('kev_v2'),
    guard_first_strict=go and accept('kev1_strict'),guard_retrained_strict=go and accept('kev_v2_strict'),
    both_kev=go and accept('kev1') and accept('kev_v2'),both_kev_strict=go and accept('kev1_strict') and accept('kev_v2_strict'))
   details.append(dict(split=split,key=k,group=x['group'],book=x['book'],vote=x['vote'],**{m:int(v)for m,v in data[k].items()}))
 parts['all_cross']=parts['external']+parts['public']
 for split,ds0 in parts.items():
  pred={}
  for n in data[ds0[0]['key']]:
   scores={x['key']:int(data[x['key']][n])for x in ds0}
   pred[n]={k for k,s in scores.items() if s}
   res=metrics(ds0,scores,1)
   summ.append(dict(split=split,group='all',method=n,**res))
   print(split,n,res['tp'],res['fp'],res['wrong_pair_accept'],round(res['f1']*100,2),round(res['fpr']*100,2))
   for g in sorted(set(x['book']for x in ds0)):
    summ.append(dict(split=split,group=g,method=n,**metrics([x for x in ds0 if x['book']==g],scores,1)))
  ci+=compare(split,ds0,pred)
 csvout('sensitivity.csv',summ);csvout('sensitivity_rows.csv',details);csvout('sensitivity_paired.csv',ci)
if __name__=='__main__':main()
