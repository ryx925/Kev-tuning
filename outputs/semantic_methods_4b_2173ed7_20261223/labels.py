from core import *
G=read(here/'groups.json');P=read(here/'pairs.json');M=read(here/'mapping.json')
def ballot(name,done=True):
 f=here/f'blind/{name}.txt';data=f.read_text(encoding='utf-8-sig')
 if done:assert '# reviewed 1-954' in data
 got=set();byrow=defaultdict(list)
 for raw in data.splitlines():
  line=raw.partition('#')[0].strip()
  if not line:continue
  cols=line.split()
  assert cols[0].isdigit() and len(cols)>=2 and 1<=int(cols[0])<=len(M),(name,raw)
  t=int(cols[0]);u,flip=M[t-1]
  grid=G[u]['grid']
  for x in cols[1:]:
   assert re.fullmatch(r'\d+-\d+',x),(name,raw)
   a,b=map(int,x.split('-'))
   if flip:a,b=b,a
   assert 0<a<=len(grid) and 0<b<=len(grid[0]),(name,raw,u,len(grid),len(grid[0]))
   assert all(a!=aa and b!=bb for aa,bb in byrow[t]),(name,raw,byrow[t])
   byrow[t].append((a,b));got.add(grid[a-1][b-1])
 return got
if __name__=='__main__':
 full='--partial'not in sys.argv
 out={}
 for x in 'abc':
  try:
   out[x]=ballot(x,full)
   print(x,len(out[x]))
  except Exception as exc:
   print('error:',x,exc)
   if full:raise
 if full:
  votes=[sum(i in out[v]for v in 'abc')for i in range(len(P))]
  for g in G:
   seen=set()
   for row in g['grid']:
    assert sum(votes[x]>=2 for x in row)<=1
    for b,x in enumerate(row):
     if votes[x]>=2:
      assert b not in seen
      seen.add(b)
  dump(here/'judgments.json',dict(sha=sha(here/'pairs.json'),judges={k:sorted(v)for k,v in out.items()},votes=votes))
  print('validation reference',Counter(v for x,v in zip(P,votes)if x['split']=='validation'and x['source']=='real'))

