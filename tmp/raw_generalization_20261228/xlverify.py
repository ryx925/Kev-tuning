from pathlib import Path
from xml.etree import ElementTree as E
import json,zipfile,math,csv,re,hashlib
here=Path(__file__).resolve().parent;out=here.parents[1]/'outputs/raw_generalization_20261228'
db=json.loads((here/'records.json').read_bytes())
ns='{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
def xlverify():
 with zipfile.ZipFile(out/'泛化结果索引.xlsx') as z:
  assert z.testzip() is None
  assert [x.get('name') for x in E.fromstring(z.read('xl/workbook.xml')).find(ns+'sheets')]==['核对总表','逐篇索引','异名活动对']
  strings=[''.join(e.itertext()) for e in E.fromstring(z.read('xl/sharedStrings.xml'))]
  for j in range(1,4):
   node=E.fromstring(z.read('xl/worksheets/sheet%d.xml'%j));values={};formulas={}
   assert len(node.findall('.//'+ns+'pane'))==(0 if j==1 else 1)
   for el in ('hyperlinks','printOptions','pageMargins','pageSetup','drawing'):assert len(node.findall(ns+el))<=1
   if j!=1:
    assert node.find('.//'+ns+'pane').get('topLeftCell')=='B2'
    t=E.fromstring(z.read('xl/tables/table%d.xml'%(j-1)))
    assert t.find(ns+'autoFilter').get('ref')==['A1:AJ716','A1:T842'][j-2]
   for e in node.iter(ns+'c'):
    k=e.get('r');tp=e.get('t');v=e.findtext(ns+'v')
    if e.find(ns+'f')is not None:formulas[k]=e.findtext(ns+'f')
    assert tp!='e',(j,k,tp,v)
    if v is None:continue
    values[k]=strings[int(v)]if tp=='s'else v if tp=='str'else float(v)
   if j==1:
    for n in [*range(8,17),21,22,23]:
     assert all(c+str(n)in formulas for c in 'DEFGHIJK')
     rr=db['records']if n==16 else [r for r in db['records']if r[1 if n>=21 else 2]==values['B'+str(n)]]
     for k,idx in [('G',5),('H',6),('I',7),('K',16)]:assert sum(r[idx]for r in rr)==values[k+str(n)]
     assert len(rr)==values['D'+str(n)]
     assert sum(r[4] in ('解析失败','结构无效')for r in rr)==values['F'+str(n)]
     if rr:assert math.isclose(values['J'+str(n)],2*sum(r[5]for r in rr)/sum(r[6]+r[7]for r in rr))
     else:assert values['J'+str(n)]=='n.a.'
   else:
    assert not formulas
    def col(i):return (col((i-1)//26) if i>26 else '')+chr(65+(i-1)%26)
    rs=db['records'if j==2 else 'pairs']
    for i,r in enumerate(rs,2):
     for no,v in enumerate(r,1):
      k=col(no)+str(i)
      x=values.get(k)
      if v is None:assert x==''or x==None,(x,v,k)
      elif isinstance(v,str):assert x==v,(k,x,v)
      else:assert math.isclose(v,x,abs_tol=1e-13),(k,x,v)
   print('verified',j,len(values),len(formulas))
if __name__=='__main__':xlverify()