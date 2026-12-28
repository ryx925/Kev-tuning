from pathlib import Path
import csv,json,sys,os,re,math
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics as pm
from reportlab.pdfbase.ttfonts import TTFont
base=Path(__file__).resolve().parent
K=base/'kev_pilot';S=base/'sft_cross_genre/scores'
dest=base.parent/'output/pdf';dest.mkdir(exist_ok=True,parents=True)
pre='--draft' in sys.argv
out=base.parent/'tmp/pdfs/kev/draft.pdf' if pre else dest/'Kev微调与SFT跨来源泛化实验.pdf'
W=612;H=824;L=43;R=W-L;D=R-L
navy='#132D47';green='#006D69';blue='#26599A';warm='#AC4721';muted='#496178';lit='#D4E0E6';tint='#EEF4F7';mint='#E2F3EF';pale='#FFF1E8';white='#FFFFFF'
for f,n in [('D','Deng'),('B','Dengb'),('N','arial'),('NB','arialbd')]:pm.registerFont(TTFont(f,f'C:/Windows/Fonts/{n}.ttf'))
c=canvas.Canvas(str(out),pagesize=(W,H))
c.setTitle('活动链实验 | Kev 微调与 SFT 跨来源泛化');c.setAuthor('RYX 实验记录')
def read(p):return json.loads(p.read_bytes())
def rows(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def pct(x,n=1):return f'{100*float(x):.{n}f}%' if x not in [None,''] else '—'
def rect(x,y,w,h,col):
 c.setFillColor(HexColor(col));c.rect(x,H-y-h,w,h,stroke=0,fill=1)
def line(x,y,x2,col=lit,lw=.6):
 c.setStrokeColor(HexColor(col));c.setLineWidth(lw);c.line(x,H-y,x2,H-y)
def text(x,y,s,z=11,col=navy,f='D',right=False,mx=None):
 s=str(s);wide=pm.stringWidth(s,f,z)
 if mx and wide>mx:z=z*mx/wide
 if (x-(pm.stringWidth(s,f,z) if right else 0))<L-1 or (x+(0 if right else pm.stringWidth(s,f,z)))>R+1:print('width!',s)
 miss=[t for t in s if ord(t) not in pm.getFont(f).face.charWidths]
 if miss:print('glyph',f,''.join(miss))
 c.setFont(f,z);c.setFillColor(HexColor(col));(c.drawRightString if right else c.drawString)(x,H-y,s)
def wrap(y,s,w=D,x=L,z=11.8,lead=19,col=navy,f='D',limit=4):
 tokens=re.findall(r"[a-zA-Z0-9_+.-]+(?:[/][a-zA-Z0-9_+.-]+)*%?|.",s)
 ls=[];a=''
 for t in tokens:
  if a and pm.stringWidth(a+t,f,z)>w-5 and t not in '，。；、）！？%》”':
   ls.append(a);a=''
  a+=t if a or t!=' ' else ''
 if a:ls.append(a)
 if len(ls)>limit:print('long',len(ls),s)
 for j,t in enumerate(ls):text(x,y+j*lead,t,z,col,f)
 return y+lead*len(ls)
def head(p,part,title,sub,cc=green):
 global color
 color=cc
 rect(L,30,22,4,color)
 text(L+30,36,'RYX   /   活动链提取研究',10.5,navy,'B')
 text(R,36,part+'     /     2026.12.27',10,muted,'B',True)
 line(L,50,R)
 text(L,90,title,23.8,navy,'B',mx=D)
 wrap(118,sub,col=muted,limit=2)
 c.bookmarkPage(str(p));c.addOutlineEntry(title,str(p))
 line(L,777,R);text(L,796,'Kev-0.8B    /    Qwen3-4B SFT      ·      离线实验记录',9,muted,'D')
 text(R,796,f'{p:02d}    /    05',9.5,muted,'NB',True)
def sec(y,s,right=''):
 rect(L,y-11,3,13,color);text(L+10,y,s,14.3,navy,'B')
 if right:text(R,y,right,9.6,muted,'D',True)
def table(y,widths,headers,grid,rh=26,high=(),align=1,sz=10.7):
 assert sum(widths)==D,(sum(widths),D)
 for k,r in enumerate([headers]+grid):
  pos=y+k*rh
  if not k:rect(L,pos,D,rh,navy)
  elif k in high:rect(L,pos,D,rh,mint)
  elif k%2==0:rect(L,pos,D,rh,tint)
  x=L
  assert len(r)==len(widths)
  for j,(s,w) in enumerate(zip(r,widths)):
   c1=white if not k else (green if k in high else navy)
   f='B' if not k or k in high else 'D'
   if isinstance(s,tuple):s,c1=s
   text(x+8 if j<align else x+w-8,pos+rh/2+3.5,s,sz if k else sz-.5,c1,f,j>=align,w-14);x+=w
 line(L,y+rh*(len(grid)+1),R)
def note(y,h,title,body,danger=False):
 cc,bg=(warm,pale) if danger else (green,mint)
 rect(L,y,D,h,bg);rect(L,y,3,h,cc)
 text(L+14,y+21,title,12.5,cc,'B')
 wrap(y+41,body,w=D-26,x=L+14,z=11,lead=16.6,limit=3)
def finish():c.showPage()
m={(r['method'],r['group']):r for r in rows(K/'metrics.csv')};frozen=read(K/'locked.json')
methods={'exact':'规范化精确匹配','nli':'单向 NLI','pretrained':'Kev 原版','nocontext':'微调 Kev · 无原文','deberta':'微调 DeBERTa','kev':'微调 Kev · 有原文'}
head(1,'01   名称判定','Kev 少误拒了 24 对改写，但误收超过上限','在同一批 Qwen3-4B SFT 输出上比较六种方法。带原文的 Kev 接受了更多合理改写，同时放过了 8 个错误名称。建议保留现有评分方式，暂不把 Kev 用作 GRPO 奖励。')
sec(178,'历史测试中的 121 对异名','两轮 AI 复核一致  /  86 对可接受，35 对应拒绝')
grid=[]
for k,l in methods.items():
 r=m[k,'test'];v=frozen[k]
 grid.append([l,str(v['epoch'] or '—'),f"{r['fn']} / 86",pct(r['frr']),f"{r['fp']} / 35",(pct(r['fpr']),warm) if float(r['fpr'])>.10 else pct(r['fpr']),pct(r['f1'])])
table(193,[132,42,72,70,72,70,68],['方法','轮次','误拒数','误拒率','误收数','误收率','正类 F1'],grid,27,[6])
wrap(402,'正类为可接受。误拒率按可接受总数计算，误收率按应拒绝总数计算。精确匹配在异名子集上全部拒绝。',z=10.3,lead=15,col=muted,limit=2)
sec(448,'锁定阈值后的误收率')
for i,(title,x,y,a,b) in enumerate([('单向 NLI',L,469,3,3),('微调 Kev · 有原文',L+273,469,3,8)]):
 text(x,y+9,title,11.6,navy,'B')
 for j,(lab,n) in enumerate([('验证',a),('测试',b)]):
  yy=y+24+j*24
  text(x,yy+9,lab,10.5,muted)
  rect(x+36,yy,149,10,tint);rect(x+36,yy,149*n/10,10,green if n<=3 else warm)
  rect(x+36+149*.35,yy-3,1,16,navy)
  text(x+239,yy+9,pct(n/35),10.6,navy,'NB',True)
wrap(558,'竖线表示 10% 误收上限。验证集有 100 个正例、35 个负例，最多可误收 3 个。各方法在满足上限的阈值中优先减少误拒。锁定后，Kev 在测试集多误收 5 个，未满足替换条件。',z=11.4,lead=18,limit=3)
note(607,82,'31 对新判对，7 对由对变错','与单向 NLI 相比，Kev 额外认对 31 个正例，也漏掉了 NLI 已认对的 7 个。误拒率差为 -27.9 个百分点，95% 区间为 -44.9 至 -19.4。误收率差为 +14.3 个百分点，区间为 -28.6 至 +40.0。')
wrap(713,'按 16 个来源组配对重采样 5,000 次，剔除 1 次无负例的误收率抽样。区间未包含选模和标注误差。121 对中有 73 对来自富兰克林一书。排除该书后 Kev 误拒 13/38、误收 3/10。',z=10.5,lead=16,col=muted,limit=3)
finish()
head(2,'02   错误与整链回放','角色颠倒会被放过，整链得分也会随之增加','固定 261 条 SFT 输出，保留原人物和节点的一对一映射。只在名称通过时增加命中，再用两端活动实例、人物和方向复核相邻边。评分变高不能直接解释为抽取能力提升。')
sec(171,'同一段原文中的两个真实模型输出','生成文本 fiction_030  /  复核编号 71、100')
wrap(194,'粮仓管理员 Bartolomeo 与助手 Renzo 一起核对粮袋数。两人的参考名称均为 checks sack tallies。',z=11.1,lead=16,limit=2)
table(222,[93,280,73,80],['人物','候选名称','AI 共识','微调 Kev'],[
['Bartolomeo','checks sack tallies with his assistant Renzo','接受','接受'],
['Renzo','checks sack tallies with his assistant Bartolomeo','拒绝',('误收',warm)]],25,align=2,sz=10.5)
wrap(318,'第二条把上下级关系写反。8 个误收中有 4 个涉及对象或角色，另有 2 个动作或状态错误、1 个无据细节、1 个事件边界错误。合理缩写通过 21/26，扩写通过 23/40，同义或拼写变化只通过 3/20。',z=11.2,lead=17,limit=3)
sec(377,'整链回放中的得分变化','同一批预测  /  严格评分与替代规则的 micro-F1')
rep={(r['method'],r['variant'],r['metric']):r for r in rows(K/'replay.csv') if r['source']=='all'}
grid=[]
for lab,model,variant in [('原严格评分','baseline','strict'),('单向 NLI + 实例边','nli','name_instance'),('Kev 仅改名称','kev','name_only'),('Kev + 实例边','kev','name_instance'),('仅保留 Kev 中共识接受项 + 实例边','kev_confirmed','name_instance'),('全部共识接受项 + 实例边','reference_Y','name_instance')]:
 grid.append([lab]+[pct(rep[model,variant,n]['f1'],2) for n in ['activity_name','edge_only','overall']]+[str(rep[model,variant,'overall']['delta_tp'])])
table(392,[201,77,78,81,89],['评分方式','名称 F1','相邻边 F1','整体 F1','净增命中项'],grid,24,[5],sz=10.2)
wrap(582,'Kev 在 213 对测试异名中放行 63 对，包括 47 对共识接受、8 对共识拒绝、6 对上游误配和 2 对分歧。仅保留其中 47 对，新增命中从 100 项降至 77 项，包括 47 个名称、19 条相邻边和 11 个出行属性。',z=11.2,lead=17,limit=3)
note(641,84,'优先检查候选召回，再扩充角色互换负例','原配对器只为地点、开始时间或时长有匹配的异名建立映射。旧版三票一致认可的 258 对测试改写中，只有 59 对进入本轮判定。旧票只用于发现漏配，不能代替本轮标签。')
wrap(746,'回放通过 11 项回归检查，涵盖反向边、重复边、同名不同实例、错误人物及出行属性独立计分。',z=10.2,col=muted,limit=1)
finish()

s=read(S/'summary.json');overall=s['overall']
g={(r['dimension'],r['group']):r for r in rows(S/'groups.csv')}
m0={r['metric']:r for r in rows(S/'metrics.csv') if r['dimension']=='overall'}
assert overall['json_valid']==194 and overall['n']==200
assert m0['overall']['tp']=='869' and m0['edge_only']['tp']=='22'
head(3,'03   跨来源泛化','200 篇跨来源文本的严格整体 F1 为 19.96%','Qwen3-4B SFT 第 3 轮在五个新来源上生成活动链。本文按仓库的 200 条测试样本计分，其余 850 条补充材料未用于训练或评估。参考标签来自模型预标注，仅部分经过语义复核。',blue)
sec(169,'六类材料的表现','整体 micro-F1  /  误差线表示按篇重采样的 95% 区间')
genres=sorted([r for (dim,l),r in g.items() if dim=='genre'],key=lambda r:-float(r['overall_f1']))
x0=199;bw=272
mx=max(.4,max(float(r['overall_high']) for r in genres))
mx=math.ceil(mx*10)/10
for t in range(round(mx*10)+1):
 xx=x0+bw*t/10/mx
 rect(xx,202,.55,165,lit);text(xx+9,194,str(t*10)+'%',8.7,muted,'N',True)
for i,r in enumerate(genres):
 yy=210+i*28;v=float(r['overall_f1']);lo=float(r['overall_low']);hi=float(r['overall_high'])
 text(L,yy+7,r['group'],11.2,navy,'B');text(x0-12,yy+7,r['n']+' 篇',9.3,muted,'D',True)
 rect(x0,yy-3,bw*v/mx,12,'#B7D4EB' if i!=5 else '#F1C5AE')
 a=x0+bw*lo/mx;b=x0+bw*hi/mx
 line(a,yy+3,b,navy,1);rect(a,yy-.5,.9,7,navy);rect(b,yy-.5,.9,7,navy)
 c.setFillColor(HexColor(blue if i!=5 else warm));c.circle(x0+bw*v/mx,H-yy-3,3.6,fill=1,stroke=0)
 text(R,yy+7,pct(v,2),11.2,navy if i!=5 else warm,'NB',True)
wrap(391,'整体 95% 区间为 17.95% 至 21.98%。各组篇幅、人物密度与来源不同，远程联系与转述只有 13 篇。分组差值不宜直接解释为题材本身造成的影响。',z=10.7,lead=16,col=muted,limit=2)
sec(447,'分项命中与分母','按所有篇目的事实计数汇总  /  各行包含重叠指标')
grid=[]
for name,k in [('整体','overall'),('人物字段','person'),('活动名称','activity_name'),('时间字段','time'),('相邻有向边','edge_only'),('出行方式与耗时','travel_info')]:
 r=m0[k];grid.append([name,r['tp'],r['predicted'],r['gold'],pct(r['precision'],2),pct(r['recall'],2),pct(r['f1'],2)])
table(460,[118,57,65,65,72,75,74],['指标','命中','预测','参考','精确率','召回率','F1'],grid,25,[1],sz=10.5)
note(655,81,'有效输出 194/200，结构通过不等于内容正确','4 篇无法解析 JSON，另有 2 篇不符合结构要求。均按无命中处理，没有样本触发 4,608 个新词元的上限。7 篇完全匹配，全部是参考为空且模型也正确返回空链的样本。')
text(L,755,'整体 F1 由总命中数计算。图中区间按篇重采样 5,000 次，未计入模型重跑或参考标签的不确定性。',9.8,muted)
finish()
head(4,'04   泛化错误诊断','先判断活动是否发生，再核对相邻活动的名称','188 篇有参考活动的文本里，45 篇输出有效空链，另有 6 篇输出无效。12 篇参考为空的文本里，模型对 5 篇给出了活动。两种错误在预告类报道中同时出现。',blue)
sec(167,'空链错误的方向','漏抽只计有效空链  /  无效输出另列')
order=['行程与活动预告','取消、延期或受阻','事故调查报告','人物行程新闻','个人游记','远程联系与转述']
grid=[]
for label in order:
 row=g['genre',label]
 e=int(row['gold_empty']);n=int(row['n'])
 grid.append([label,str(n),str(row['nonempty_missed'])+' / '+str(n-e),str(row['empty_false_positive'])+' / '+str(e) if e else '—',row['invalid'],pct(row['activity_name_f1'],1)])
table(180,[143,43,106,95,58,81],['分组','篇数','漏抽 / 非空参考','误报 / 空参考','无效','名称 F1'],grid,24,sz=10.6)
wrap(370,'X0003   决赛预告也回顾了两场已结束的半决赛。参考保留 5 个活动，模型却把整篇判为空。',z=11.3,lead=17,limit=2)
wrap(406,'X0102   两位总统预计稍后会面。模型把会面和展示桥梁设计都当成已经发生的活动，参考为空。',z=11.3,lead=17,limit=2)
sec(475,'652 条相邻边为何只命中 22 条','沿用严格计分规则  /  每条参考边只归入一类')
from collections import Counter
dist=Counter(r['status'] for r in rows(S/'edge_diagnosis.csv'))
distvals=[(dist['invalid']+dist['valid_empty'],'无效或空链','#7F97AC'),(dist['unmatched_actor'],'人物未配对','#AABCC9'),(dist['neither_name']+dist['one_name'],'端点名称不全','#C76539'),(dist['both_names_no_edge'],'未配到同向边','#E9B087'),(dist['match'],'命中',green)]
assert [n for n,_,_ in distvals]==[72,36,517,5,22]
xx=L
for n,_,cl in distvals:
 w=D*n/652;rect(xx,495,w,16,cl);xx+=w
xx=L
for (n,lab,cl),ww in zip(distvals,[118,108,123,111,66]):
 rect(xx,525,8,8,cl);text(xx+12,533,f'{lab} {n}',9.7,navy,'D');xx+=ww
wrap(563,'在人物可匹配的链中，有 333 条参考边两端活动名都不匹配，184 条只匹配一端。严格评分要求名称规范化后一致，因此这里混合了漏抽、改写与错抽。只有 5 条两端名称都出现却未匹配同向边。',z=11.2,lead=17,limit=3)
note(618,85,'下一轮优先补两类样本','先补“未来安排与已发生事件同段”的对照，逐句区分预告和事实。再补同一事件中的角色互换、动作合并与省略必要对象。边评分先核实两端事件，再判方向、方式和耗时。')
wrap(730,'历史 261 段严格 F1 为 32.58%，比本次高 12.62 个百分点。新测试使用仓库指定的系统提示词，来源和参考标注也有变化，不能把差值全部归因于泛化能力。',z=10.4,lead=15,col=muted,limit=3)
finish()

head(5,'05   数据与复现','训练、选模与测试各用哪些数据','训练候选全部为构造样本。两项实验使用相同的 Qwen3-4B SFT 检查点，历史名称测试和跨来源整链测试分开计分。原有模型、评分器与训练集保持不变。',blue)
sec(167,'Kev 训练与对照','Qwen3.5-0.8B-Base   /   Kev-0.8B')
wrap(191,'仅从 12 月 17 日版训练集选择 160 个活动，构造 104 组动作改写、56 组地点增删。另构造 96 个有时间或地点对照的事件。每组一正一负，共 512 对弱标签，未逐条人工确认。',z=11.4,lead=17.5,limit=3)
wrap(251,'窗口按参考名定位，至多 115 词。28 个地点扩写正例中，12 个地点只在窗口外逐字出现，可能引入噪声。冻结基座，训练 LoRA 和指针头 2 轮，批量 8，学习率 0.00002，BF16 混合精度。',z=11.4,lead=17.5,limit=3)
sec(309,'另外构造的时间与地点对照','48 组  /  每组正负两条都对才算通过')
table(323,[157,83,89,86,111],['方法','正确组数','成对正确率','选中轮次','评估速度（对/秒）'],[
 ['单向 NLI','0 / 48','0.0%','—','362.7'],
 ['原版 Kev','38 / 48','79.2%','—','37.5'],
 ['微调 Kev · 无原文','0 / 48','0.0%','1','93.9'],
 ['微调 Kev · 有原文','48 / 48','100.0%','2','41.7'],
 ['微调 DeBERTa','47 / 48','97.9%','1','211.9']],23,[4],sz=10.2)
wrap(480,'对照组交换证据中的日期或地点，使用训练未见的动作及人物。模板与训练相近，只能检验特定事实。速度基于同卡 520 条推理，含原文与否、批量和精度各异，未计模型加载。',z=10.5,col=muted,lead=16,limit=3)
sec(531,'数据边界与阈值','验证集选轮次与阈值  /  测试结果仅作历史诊断')
wrap(555,'验证 249 段、测试 261 段，由同一检查点生成。共 424 对规范化后异名，两次独立 AI 复核一致 390 对。去掉 130 对误配、4 对存疑和 34 对分歧，验证留 135 对，测试留 121 对。',z=11.1,lead=17,limit=3)
wrap(610,'历史测试中，真实原文的 Kev 误拒为 37/74，误收为 7/33。生成原文对应 2/12 和 1/2。单向 NLI 使用本地 DeBERTa-v3-base，以参考名为前提、候选名为假设，未复用原报告的小模型分数。',z=11.1,lead=17,limit=3)
note(661,81,'阈值接近 1，保留完整数值','验证选中 0.9999995231628418。若将阈值直接改成 1，测试正确接受会从 47 降至 4。分数已高度集中，也未做概率校准。复核时请使用 locked.json 中的阈值。',True)
text(L,761,'版本及命令见随附实验说明。训练、评分及所有表中数值均来自本机实跑。',9.8,muted)
finish()
c.save()

