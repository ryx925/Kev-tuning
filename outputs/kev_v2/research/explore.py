from metrics import *
from difflib import SequenceMatcher
from scipy.stats import spearmanr
def logp(p,k=1e-7):
 return np.log(np.clip(p,k,1-k)/np.clip(1-p,k,1-k))
def words(r,k):
 return [s for s in re.findall(r'[a-z0-9]+',re.sub(r"(\w)'d\b",r'\1ed',r[k].casefold().replace('’',"'"))) if s not in ['a','the','an']]
def feat(r):
 g=words(r,'g');p=words(r,'p');n=min(len(g),len(p));m=max(len(g),len(p))
 joined=' '.join(g),' '.join(p)
 common=sum((Counter(g)&Counter(p)).values())
 return dict(tri=SequenceMatcher(None,*joined,autojunk=False).ratio(),dice=2*common/(n+m),first=float(p[0]==g[0]),contain=common/max(n,1),ratio=n/m,neg=float(bool((set(g)^set(p))&set('and then while or no never not again first'.split()))))
def features(d):
 names=['kev0','kev1','kev2','nocontext1','nocontext2','deberta1','deberta2','qwen_ab','qwen_ba','context_ab','context_ba','base_ab','base_ba','small_ab','small_ba','framed_ab','framed_ba','distil_ab','distil_ba']
 x={k:np.array([r[k] for r in d]) for k in names};f=[feat(r) for r in d]
 z={k:np.array([q[k]for q in f]) for k in f[0]}
 for k in ['kev0','kev1','kev2','nocontext1','nocontext2','deberta1','deberta2']:
  z[k]=logp(x[k])
 for k in ['qwen','context','base','small','distil','framed']:
  a,b=x[k+'_ab'],x[k+'_ba']
  z[k+'_ab']=logp(a);z[k+'_ba']=logp(b)
  z[k+'_min']=logp(np.minimum(a,b))
  z[k+'_max']=logp(np.maximum(a,b))
  z[k]=(logp(a)+logp(b))/2
 return z
if __name__=='__main__':
 d,y,g=dev()
 z=features(d);base=z['kev1'];results=[]
 def show(tag,s):
  q=report(y,s,g)
  results.append(dict(tag=tag,**q))
  print(f"{tag:20} {q['auc']:.3f} {q['t']:.4g} {q['tp']}/{q['fp']} {q['tp_oof']}/{q['fp_oof']}  {q['t_min']:.4g}-{q['t_max']:.4g}")
 for k,s in z.items():
  show('kev1+'+k,base+5*s/np.std(s))
 print('combinations')
 for name,s in [('k',z['kev1']),('k12',(z['kev1']+z['kev2'])/2),('kd',z['kev1']+z['deberta1']),('kq',z['kev1']+z['qwen_min']/3),('kn',z['kev1']+z['base_ab']),('kx',z['kev1']+z['context_min']/3)]:
  for k,x in [('none',0),('raw',z['base_ab']),('q',z['qwen']/3),('ctx',z['context']/3),('qd',z['qwen']/3+z['deberta1']),('lex',5*z['dice']+5*z['tri']),('lexq',5*z['dice']+5*z['tri']+z['qwen']/3)]:
   show(name+'+'+k,s+x)
 print('permutation')
 for k in ['kev1','kev2','deberta1','qwen_ab','context_ab','nocontext1','base_ab','framed_ab','small_ab','distil_ab','dice','first']:
  print(k,[(g_,int((g==g_).sum()),round(float(z[k][g==g_].mean()),1)) for g_ in sorted(set(g))if not g_.startswith('generated')])
 to_csv('exploration.csv',results)
