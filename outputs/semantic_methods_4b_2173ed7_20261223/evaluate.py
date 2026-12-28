from methods import *
f=read(here/'frozen.json')
assert f['method_hash']==sha(here/'methods.py') and f['label_hash']==sha(here/'judgments.json')
Z=np.load(here/'scores.npz')
counts=Counter()
names=['overall','activity_name','edge_only','activity','travel','travel_info','time']
tab={z['label']:z for z in f['rows']}
pred={l:match(Z[w['method']],w['t'],'test')for l,w in tab.items()}
pred.update(reference={i for i in samples('test','all')if Y[i]},strict=set())
old={tuple(json.loads(r['key'])):int(r['left_ok'])+int(r['right_ok']) for r in csv.DictReader((orig/'context/stage2.csv').open(encoding='utf-8-sig')) if r['category']=='activity_name'}
def oldlab(x):
 return old.get((x['id'],x['pi'],x['i'],x['gi'],x['j']),-1)
def groupbycase(ids):
 d=defaultdict(list)
 for i in sorted(ids):d[P[i]['id']].append(i)
 return d
from functools import lru_cache
@lru_cache(None)
def score(k,sel):
 r=C[k];st=r['st']
 if not sel:return st
 pc=deepcopy(r['pc'])
 for i in sel:
  x=P[i];pi,gi,u,v=[x[t]for t in ('pi','gi','i','j')]
  pc[pi]['nodes'][u]['activity_name']=r['gc'][gi]['nodes'][v]['activity_name']
 m=adj.compare_adjacent(json.dumps({'chains':pc}),{'chains':r['gc']})
 assert m['json_valid']
 m=m['metrics']
 assert m['activity_name']['tp']==st['activity_name']['tp']+len(sel),(k,sel)
 assert all(m[b][a]==st[b][a]for b in names for a in ['predicted','gold'])
 return m
def micro(ms,field):
 return prf(*(sum(x[field][f]for x in ms)for f in ['tp','predicted','gold']))
results=[];details=[];metrics=[];per=defaultdict(dict)
def report(label,ids,source='real',omit=()):
 pool=samples('test',source,omit)
 ids=ids&pool
 keys=[k for k,r in C.items() if r['split']=='test' and (source=='all' or r['source']==source) and r['book']not in omit]
 src=source+('_noIT'if omit else '')
 d=groupbycase(ids);ref=groupbycase({i for i in pool if Y[i]})
 row=dict(label=label,source=src,samples=len(keys),**classify(ids,pool))
 row.update(vote0=sum(V['votes'][i]==0 for i in ids),vote1=sum(V['votes'][i]==1 for i in ids),vote2=sum(V['votes'][i]==2 for i in ids),vote3=sum(V['votes'][i]==3 for i in ids),prior_reviewed=sum(oldlab(P[i])>=0 for i in ids),prior_approved=sum(oldlab(P[i])==2 for i in ids))
 rr=[];vv=[];ss=[]
 for k in keys:
  hit=[i for i in d[k] if Y[i]]
  m=score(k,tuple(d[k]));w=score(k,tuple(hit));st=C[k]['st']
  rr.append(m);vv.append(w);ss.append(st)
  if src=='real':
   per[label][k]=(len(hit),len(d[k]),len(ref[k]))
   details.append(dict(label=label,id=k,book=C[k]['book'],pairs=len(d[k]),correct=len(hit),errors=len(d[k])-len(hit),known=len(ref[k]),strict=st['overall']['tp'],auto=m['overall']['tp'],verified=w['overall']['tp'],edges_strict=st['edge_only']['tp'],edges_auto=m['edge_only']['tp'],edges_verified=w['edge_only']['tp']))
 for fld in names:
  for prefix,arr in [('auto',rr),('verified',vv)]:
   agg=micro(arr,fld);metrics.append(dict(label=label,source=src,score=prefix,metric=fld,**agg))
   row[prefix+'_'+fld]=agg['f1'];row[prefix+'_'+fld+'_tp']=agg['tp']
 row.update(n_changed=sum(u['overall']['tp']!=v['overall']['tp']for u,v in zip(ss,rr)),n_over=sum(u['overall']['tp']>v['overall']['tp']for u,v in zip(rr,vv)))
 results.append(row)
for label,ix in pred.items():
 for src in ['real','generated','all']:report(label,ix,src)
 report(label,ix,'real',('IT',))
d={r['label']:r for r in results if r['source']=='real'}
for name,typ in [('strict','strict'),('original','full_rescore')]:
 ref=read(orig/'nli/summary.json')[typ]
 for src in ('real','all','generated'):
  chk=next(r for r in results if r['label']==name and r['source']==src)
  for k in names:assert ref[src][k]['tp']==chk['auto_'+k+'_tp'],(name,src,k)
csvout(here/'results.csv',results);csvout(here/'by_metric.csv',metrics);csvout(here/'by_passage.csv',details)
dump(here/'results.json',results)
dump(here/'accepted.json',{l:sorted(ix) for l,ix in pred.items()})
amb=[]
for i,q in enumerate(P):
 if q['split']!='test':continue
 amb.append(dict(pair=i,id=q['id'],source=q['source'],book=C[q['id']]['book'],actor=q['actor'],prediction=q['p'],gold=q['g'],prediction_chain=q['pi']+1,prediction_pos=q['i']+1,gold_chain=q['gi']+1,gold_pos=q['j']+1,positive_votes=V['votes'][i],prior_votes=oldlab(q),**{l:int(i in ix)for l,ix in pred.items()if l not in ('strict','reference')}))
csvout(here/'test_pairs.csv',amb)
# Paired resampling by test passage. The reference is kept fixed.
rng=np.random.default_rng(20261223);keys=list(per['original']);n=len(keys)
w=rng.multinomial(n,[1/n]*n,size=10000).astype(float)
boot=[];base=None
for name,data in per.items():
 tp,total,actual=(w@np.array([data[k]for k in keys],float)).T
 vals={'precision':np.divide(tp,total,out=np.zeros_like(tp),where=total>0),'recall':tp/actual,'f1':(2*tp)/(total+actual),'tp':tp,'fp':total-tp}
 if base is None:base=vals
 for key,x in vals.items():
  a,b=np.quantile(x,[.025,.975]);c,e=np.quantile(x-base[key],[.025,.975])
  boot.append(dict(label=name,metric=key,low=a,high=b,vs_base_low=c,vs_base_high=e))
csvout(here/'bootstrap.csv',boot)
for l in ['strict','original','g2p68','distil90','small97','qwen50','context50',*[r['label']for r in f['rows']if r['method']==r['label']],f['selected']['balanced']['label'],'reference']:
 r=d[l]
 print(l,tab.get(l,{}).get('t','-'),r['tp'],r['fp'],*[round(100*r[v],2) for v in ['precision','recall','f1','auto_overall','verified_overall','auto_edge_only','verified_edge_only']],r['prior_approved'],r['prior_reviewed'])
print('MAJORITY',Counter(V['votes'][i]for i in TE),'review cross-check',Counter((V['votes'][i],oldlab(P[i]))for i in TE if oldlab(P[i])>=0))

