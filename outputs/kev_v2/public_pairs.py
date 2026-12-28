from external import *
home=Path('../cross_all')
md={r['id']:r for r in csv.DictReader((home/'input/supplemental/index_515.csv').open(encoding='utf-8-sig'))}
preds={r['id']:r for r in rows(home/'pred_public.jsonl')}
out=[]
for r in rows(home/'input/supplemental/public_515.jsonl'):
 k=r['id']
 if k not in preds:continue
 raw=preds[k]['raw_output']
 if not a.compare_adjacent(raw,{'chains':r['chains']})['json_valid']:continue
 pc=json.loads(raw)['chains'];gc=r['chains']
 for pi,gi in a.person_map(pc,gc,True)[0].items():
  pn=pc[pi]['nodes'];gn=gc[gi]['nodes']
  for i,(_,j) in a.node_map(pn,gn).items():
   g=gn[j]['activity_name'].strip();p=pn[i]['activity_name'].strip()
   if a.norm(g)==a.norm(p):continue
   out.append(dict(key=f'pub/{k}/{pi}/{gi}/{i}/{j}',id=k,pi=pi,gi=gi,i=i,j=j,actor=gc[gi]['person']['person_name'],p=p,g=g,split='public',source=md[k]['source_code'],group=k,book=md[k]['genre']))
print(len(preds),len(out),collections.Counter(x['book'] for x in out))
order={v:i for i,v in enumerate(preds)}
out.sort(key=lambda x:order[x['id']])
for j,x in enumerate(out,1):x['no']=j
dest=Path('public_pairs.jsonl')
if dest.exists():assert out[:len(rows(dest))]==rows(dest)
dest.write_bytes(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in out).encode())
if len(preds)==515:print('final',len(out))
