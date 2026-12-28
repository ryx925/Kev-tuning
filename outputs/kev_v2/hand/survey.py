from hand import *
bybook=defaultdict(lambda:defaultdict(list))
for r in rows():bybook[meta[r['id']]][r['id']].append(r)
rgen=random.Random(225)
all_r=[]
def weight(r):
 g=norm(r['g'])
 w=float(bool(re.search(r'\b(?:sent|paid|brought|ordered|asked|gave|given|heard|presented|promised|hoped|planning|intended|sold|met|received|taught|learnt|wrote|said|explained|proposed|offered|advised|requested|invited|attempted|began|urged|interviewed|persuaded|talked|dined|supped|felt|studied|showed|listened|warned|left|called|talked|reminded|told|made|refused|agreed|intended|taken|speaking|convinced|tried|trying|preparing|started)\b',g,re.I)))
 return .3*w+.2*(5<=len(g.split())<=11)+rgen.random()*.7
for book,db in sorted(bybook.items(),key=lambda p:len(p[1])):
 candidates=list(db.values())
 rgen.shuffle(candidates)
 for rr in candidates[:9]:
  r=max(rr,key=weight)
  all_r.append(r)
def show(ii):
 for i in ii:
  r=all_r[i]
  print(f"{i} {r['actor']} | {norm(r['g'])}\n  {r['snippet']}")
if __name__=='__main__':
 print(len(all_r))
 if len(sys.argv)==1:print(Counter(meta[x['id']] for x in all_r))
 else:show(range(*map(int,sys.argv[1:])))
