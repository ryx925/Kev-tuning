from core import *
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from difflib import SequenceMatcher
import unicodedata
P=read(here/'pairs.json');G=read(here/'groups.json');C={q['id']:q for q in read(here/'cases.json')}
def samples(split,source='real',exclude=()):
 return {i for i,x in enumerate(P)if x['split']==split and (source=='all'or x['source']==source) and C[x['id']]['book'] not in exclude}
VA=samples('validation');TE=samples('test')
V=read(here/'judgments.json')
assert V['sha']==sha(here/'pairs.json')
Y=np.asarray(V['votes'])>=2
def load(name):
 obj=read(here/(name+'.json'))
 assert obj['sha']==sha(here/'pairs.json')
 v=np.array(obj['scores'])
 assert v.shape==(len(P),2) and np.isfinite(v).all()
 return v
def cleaned(x):
 x=unicodedata.normalize('NFKC',x.casefold()).replace('’',"'")
 x=re.sub(r"(\w)'d\b",r"\1ed",x)
 return [w for w in re.findall('[a-z0-9]+',x)if w not in {'the','a','an'}]
def lexical(x):
 p=cleaned(x['p']);g=cleaned(x['g'])
 joint=set(p)&set(g)
 pc=' '.join(p);gc=' '.join(g)
 def code(x):return Counter(x[i:i+3]for i in range(len(x)-2))
 cx=code(pc);cy=code(gc)
 tri=2*sum((cx&cy).values())/max(1,sum(cx.values())+sum(cy.values()))
 common=sum((Counter(p)&Counter(g)).values())
 word=2*common/max(1,len(p)+len(g))
 front=float(bool(p and g and p[0]==g[0]))
 size=min(len(g),len(p))/max(1,len(g),len(p))
 sim=SequenceMatcher(None,pc,gc,autojunk=False).ratio()
 seq=SequenceMatcher(None,p,g,autojunk=False).ratio()
 ov=common/max(1,min(len(g),len(p)))
 def conflict(keys):
  return float(bool(set(p)&keys)!=bool(set(g)&keys))
 neg=conflict({'no','not','never','none','without','neither','nor','cannot','nothing','refused','t'})
 extra=conflict({'and','then','also','afterwards','while','before','after','but'})
 c=C[x['id']];pn=c['pc'][x['pi']]['nodes'][x['i']];gn=c['gc'][x['gi']]['nodes'][x['j']]
 def eq(k):return float(bool(pn[k]) and norm(pn[k])==norm(gn[k]))
 places=eq('activity_place')
 timing=max(eq('activity_start_time'),eq('activity_duration'))
 return [sim,word,seq,tri,front,size,ov,neg,extra,places,timing,float(pc==gc and bool(pc))]
def trained(X,tag):
 # Only validation books enter fitting. Tune cutoffs using held-out-book validation scores.
 X=np.asarray(X).astype(float)
 books=np.array([C[q['id']]['book']for q in P])
 train=np.array(sorted(VA));assert all(P[j]['split']=='validation'for j in train)
 def fit(sel):
  z=X[sel];y=Y[sel].astype(float)
  def fg(w):
   a=z@w[:-1]+w[-1]
   loss=np.sum(np.logaddexp(0.,a)-a*y)+.5*(w[:-1]@w[:-1])
   d=expit(a)-y
   return loss,np.r_[z.T@d+w[:-1],d.sum()]
  r=minimize(fg,np.zeros(z.shape[1]+1),jac=True,method='L-BFGS-B',options={'maxiter':400,'ftol':1e-11})
  assert r.success
  return r.x
 def pred(w,sel):return expit(X[sel]@w[:-1]+w[-1])
 w=fit(train)
 s=pred(w,slice(None));weights={'all':w.tolist()}
 for b in sorted(set(books[train])):
  out=train[books[train]==b];inside=train[books[train]!=b]
  w=fit(inside);s[out]=pred(w,out)
  weights[b]=w.tolist()
 dump(here/(tag+'_fit.json'),weights)
 return s
def compatible(x):
 # Only reject semantic risks. No positive match is created here.
 p,g=[cleaned(x[k])for k in ['p','g']]
 if not p or not g:return False
 def asym(vocab):
  return bool(set(p)&vocab)!=bool(set(g)&vocab)
 # Abstain on asymmetric denial, new occurrence, plan vs execution, compound action, or role report.
 if any(asym(set(words.split()))for words in [
  'no not never cannot without nor refused denied',
  'again twice another still repeatedly thrice second first once',
  'planned planning tried attempted intended wanted hoped',
  'and then also afterwards subsequently',
 ]):return False
 spoken=set('said told replied answered stated declared reported related mentioned explained wrote informed'.split())
 if (p[0]in spoken)!=(g[0]in spoken):return False
 # Explicit opposing directions and inconsistent quantities.
 left=set(p);right=set(g)
 for a,b in [('past beyond','until toward towards'),('gave sent taught','received learnt learned'),('entered arrived','departed exited'),('before','after'),('upstairs','downstairs'),('bought','sold')]:
  u,v=set(a.split()),set(b.split())
  if ((left&u and right&v)or(right&u and left&v))and not (left&right&(u|v)):return False
 return {a for a in p if a.isdigit()}=={a for a in g if a.isdigit()}
def guard_scores(scores,ok,gap=.08):
 out=np.where(ok,scores,0.)
 # Symmetric margin at either endpoint over all alternatives for that actor.
 for g in G:
  for mat in (g['grid'],zip(*g['grid'])):
   for row in mat:
    if len(row)<2:continue
    best,second=sorted(row,key=lambda j:-scores[j])[:2]
    for j in row:
     if j!=best or scores[best]-scores[second]<gap:out[j]=0
 return out
def get_models(withctx=True):
 a=load('base');b=load('small');d=load('distil');f=load('framed');q=load('qwen')
 l=np.array([lexical(x) for x in P])
 def lo(x):return np.min(x,axis=1)
 def hi(x):return np.max(x,axis=1)
 def feats(xs):
  return np.column_stack([u for z in xs for u in [lo(z),hi(z),np.sqrt(np.prod(z,axis=1))]])
 def qfeat(z):
  zz=np.clip(z,1e-7,1-1e-7);zz=np.log(zz/(1-zz))/8
  return np.column_stack([lo(z),hi(z),lo(zz),hi(zz)])
 nli3=np.column_stack([lo(a),lo(b),lo(d)])
 m={'base':lo(a),'oneway':a[:,0],'small':lo(b),'distil':lo(d),'framed':lo(f),'vote':np.median(nli3,axis=1),'lexical':.45*l[:,0]+.3*l[:,2]+.25*l[:,3],'qwen':lo(q),'cheap':trained(np.c_[l,feats([a,f])],'cheap'),'mix_nli':trained(np.c_[l,feats([a,b,d,f])],'mix_nli'),'mix_q':trained(np.c_[l,qfeat(q)],'mix_q'),'mix_both':trained(np.c_[l,feats([a,f]),qfeat(q)],'mix_both')}
 # Direct high-precision agreement without supervised fitting.
 m['agree']=np.where(lo(q)>=.5,(lo(a)+lo(f))*.5,0.)
 if withctx:
  u=load('context')
  m.update(context=lo(u),both_q=np.minimum(lo(u),lo(q)),mix_context=trained(np.c_[l,qfeat(q),qfeat(u)],'mix_context'),mix_all=trained(np.c_[l,feats([a,b,d,f]),qfeat(q),qfeat(u)],'mix_all'))
 ok=np.asarray([compatible(x) for x in P])
 for key in ['base','framed','mix_both','mix_q','mix_context','mix_all']:
  if key in m:m['guard_'+key]=guard_scores(m[key],ok)
 return m
def match(scores,t,split):
 selected=set()
 for g in G:
  if g['split']!=split:continue
  grid=g['grid'];k=1+min(len(grid),len(grid[0]))
  if not any(scores[v]>=t for row in grid for v in row):continue
  mat=[[k+scores[v]if scores[v]>=t else 0. for v in row]for row in grid]
  selected.update(grid[i][j]for i,j in assignment(mat).items())
 return selected
def classify(accepted,pool):
 a=accepted&pool
 tp=sum(int(Y[x])for x in a);n=len(a);total=sum(int(Y[x]) for x in pool)
 return dict(accepted=n,tp=tp,fp=n-tp,fn=total-tp,positive=total,precision=tp/max(n,1),recall=tp/max(total,1),f1=2*tp/max(1,total+n))
def grid():
 return sorted(set([i/100 for i in range(1,100)]+[.0001,.001,.002,.005,.015,.025,.035,.045,.055,.065,.075,.085,.095,.992,.994,.995,.996,.998,.999,.9995,.9999,.99995,.99999,.999999,.9999999,1.]))
def tune(m,va=VA):
 from functools import lru_cache
 recs=[];choices=[]
 def add(tag,name,t):
  s=m[name];ix=match(s,t,'validation')
  d=dict(label=tag,method=name,t=float(t),**classify(ix,va))
  d['eligible']=d['precision']>=.90 and d['accepted']>=30
  choices.append(d)
 add('original','base',.68);add('g2p68','oneway',.68)
 add('small97','small',.97);add('distil90','distil',.90)
 add('qwen50','qwen',.5)
 if 'context'in m:add('context50','context',.5)
 for name,s in m.items():
  by=[]
  for t in grid():
   ix=match(s,t,'validation')
   a=ix&va;n=len(a);tp=sum(int(Y[i])for i in a)
   by.append(dict(method=name,t=t,accepted=n,tp=tp,fp=n-tp,precision=tp/max(n,1),f1=2*tp/(sum(Y[list(va)])+n)))
  recs+=by
  use=[z for z in by if z['accepted']>=30]
  passing=[z for z in use if z['precision']>=.90]
  best=max(passing,key=lambda z:(z['tp'],z['precision'],z['t']))if passing else max(use or by,key=lambda z:(z['precision'],z['tp'],z['t']))
  add(name,name,best['t'])
  mid=max(by,key=lambda z:(z['f1'],z['precision'],z['t']))
  add(name+'_balanced',name,mid['t'])
 return choices,recs
def select(out):
 valid=[d for d in out if d['label']==d['method']and d['eligible']]
 balanced=[d for d in out if d['label'].endswith('_balanced')]
 hv=max(valid,key=lambda d:(d['tp'],d['precision']))if valid else None
 ha=max(balanced,key=lambda d:(d['f1'],d['precision']))
 return dict(precision=hv,balanced=ha)
if __name__=='__main__':
 full='--partial'not in sys.argv
 m=get_models(full);out,recs=tune(m);sel=select(out)
 print('real validation only')
 for r in out:
  print(r['label'],r['t'],r['tp'],r['fp'],*[round(r[z]*100,2)for z in ('precision','recall','f1')],r['eligible'])
 print(sel)
 if full:
  csvout(here/'calibration.csv',recs);csvout(here/'frozen.csv',out);dump(here/'frozen.json',dict(rows=out,selected=sel,method_hash=sha(here/'methods.py'),label_hash=sha(here/'judgments.json')))
  np.savez(here/'scores.npz',**m)

