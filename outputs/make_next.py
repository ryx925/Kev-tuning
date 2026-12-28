from pathlib import Path
import csv,json,sys,os,re,math
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics as pm
from reportlab.pdfbase.ttfonts import TTFont
base=Path(__file__).resolve().parent
K=base/'kev_next'
dest=base.parent/'output/pdf';dest.mkdir(exist_ok=True,parents=True)
pre='--draft' in sys.argv
out=base.parent/'tmp/pdfs/kev/draft.pdf' if pre else dest/'Kev单模型续训与SFT泛化实验.pdf'
W=612;H=824;L=43;R=W-L;D=R-L
navy='#132D47';green='#006D69';blue='#26599A';warm='#AC4721';muted='#496178';lit='#D4E0E6';tint='#EEF4F7';mint='#E2F3EF';pale='#FFF1E8';white='#FFFFFF'
for f,n in [('D','Deng'),('B','Dengb'),('N','arial'),('NB','arialbd')]:pm.registerFont(TTFont(f,f'C:/Windows/Fonts/{n}.ttf'))
c=canvas.Canvas(str(out),pagesize=(W,H))
c.setTitle('Kev 单模型续训与 SFT 泛化实验');c.setAuthor('RYX 实验记录')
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
  if a and pm.stringWidth(a+t,f,z)>w-12 and t not in '，。；、）！？%》”':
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
 text(R,36,part+'     /     2026.12.28',10,muted,'B',True)
 line(L,50,R)
 text(L,90,title,23.8,navy,'B',mx=D)
 wrap(118,sub,col=muted,limit=2)
 c.bookmarkPage(str(p));c.addOutlineEntry(title,str(p))
 line(L,777,R);text(L,796,'Kev-0.8B     /     单模型判定      ·      活动名称复核',9,muted,'D')
 text(R,796,f'{p:02d}    /    08',9.5,muted,'NB',True)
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


M=rows(K/'metrics.csv');CI=rows(K/'paired.csv');G=rows(K/'groups.csv')
A=read(K/'locked.json');S=rows(K/'SFT泛化汇总.csv');RANK=rows(K/'ranking.csv')
def choose(b='main'):return A[b]['choice']
def get(n=None,b='main',part='all_cross'):
 return next(x for x in M if x['budget']==b and x['split']==part and x['method']==(n or choose(b)))
def ci(n=None,b='main',ref='nli',metric='f1',part='all_cross'):
 return next(x for x in CI if x['budget']==b and x['split']==part and x['method']==(n or choose(b)) and x['baseline']==ref and x['metric']==metric)
def bounds(r):return f"{float(r['delta_pp']):+.2f} [{float(r['lo_pp']):+.2f}, {float(r['hi_pp']):+.2f}]"
def d(r,k):return float(r[k])
def val(n=None,b='main'):return A[b]['records'][n or choose(b)]
def delta(r,baseline,k='f1'):return f"{100*(d(r,k)-d(baseline,k)):+.2f}"
def f2(v):return pct(v,2)
def fmt(x):
 return '' if not x else f'{float(x.strip("%")):.2f}%'
def counts(r):return f"{r['tp']} / {r['fp']}"
ma=get();baseN=get('nli');prev=get('E0');tgt=get(b='tight');middle=get(b='mid')
titles={'C':'短程对照','E1':'扩充集旧损失','E2':'动态难例','E4':'对比损失','E6':'R-Drop','E7':'组合','E0':'上轮入选','old':'早期基线','loss':'仅改损失'}
for i in (5,10,20):titles[f'E3_{i}']=f'前 {i}% 负例'
for i in (30,50,70,100):titles[f'E5_{i}']=f'SFT 占 {i}%'
for n in A['main']['records']:
 if n.startswith('repeat_'):titles[n]='复验 '+n[7:]

head(1,'主结果   /   01','Kev 的改写判定优于 NLI，误收仍偏高','只改动 Kev 自身的 LoRA 微调和损失。主实验与补充实验分别报告。原 SFT 不更新，离线生成和 Kev 计算在同一张显卡上串行运行。')
for j,(s,k,v) in enumerate([('原单向 NLI','37.33%','误收 11 / 220'),('常规 E3 · 前 10% 负例','59.96%','误收 34 / 220'),('严格 E2 · 动态难例','45.79%','误收 15 / 220')]):
 x=L+j*179
 rect(x,161,168,102,mint if j==1 else tint)
 text(x+11,183,s,11,green if j==1 else navy,'B')
 text(x+11,218,k,25,green if j==1 else navy,'NB')
 text(x+11,245,v,11,muted)
sec(302,'跨文体改写判定','715 篇公开文本 · 562 对正负共识')
def one(label,a):
 return [label,a['tp'],a['fp'],f2(a['precision']),f2(a['recall']),f2(a['f1']),f2(a['fpr'])]
table(319,[115,46,45,82,78,77,83],['工作点','TP','FP','精确率','召回率','F1','误收率'],[one(n,r)for n,r in [('原 NLI',baseN),('上轮 Kev · E0',prev),('常规 · E3',ma),('中间 · E3',middle),('严格 · E2',tgt)]],rh=25,high=[3])
wrap(496,'常规 E3 比原 NLI 多识别出 80 对正确改写，也多收了 23 对错误描述。F1 高 22.64 个百分点，按篇配对的 95% 区间为 +16.02 至 +29.37。相较上轮 E0 只高 0.61 个百分点，区间为 -0.42 至 +1.85。',z=11.4,lead=18)
wrap(565,'若把两者的误收上限都固定为 22 个，再看排序能达到的召回率，E3 为 38.01%，NLI 为 29.24%。差值区间为 -4.19 至 +20.62 个百分点，尚不能确认同等风险下的优势。该诊断未用于定阈。',z=11.4,lead=18)
note(648,99,'主实验未同时达到两项目标','预设目标是相对原 NLI 的 F1 至少高 10 个百分点，且误收率不超过 10%。常规档超过误收上限，严格档相对原 NLI 高 8.46 个百分点。若比较同样严格验证条件的 NLI（32.37%），E2 高 13.42 个百分点。',True)
finish()
head(2,'消融   /   02','数据扩充与损失改动各带来什么','四个检查点组成两组同数据、不同损失的对照。常规验证均选择第 1 轮。E1 为本轮新训练，其余三项取自已有的独立单模型记录。')
sec(163,'相同数据下比较损失','公开合并 · 562 对')
def ab(n,label,sz,loss):
 r=get(n);return [label,sz,loss,r['tp'],r['fp'],f2(r['f1']),f2(r['fpr']),f2(r['auc'])]
table(181,[80,61,78,46,44,73,73,71],['实验','样本','损失','TP','FP','F1','误收率','AUC'],[ab('old','早期 Kev','674','原损失'),ab('loss','仅换损失','674','难例损失'),ab('E1','E1','1,492','原损失'),ab('E0','E0','1,492','难例损失')],rh=28,high=[4],align=1)
wrap(352,'训练集扩充后，原损失下的误收从 60 降至 33，难例损失下从 45 降至 30。扩充数据改变了样本组成与更新次数，不能把下降全部归给难例构造。',z=11.6)
sec(422,'固定 1,492 条样本，观察损失差异')
wrap(448,f"从 E1 切换到 E0，误收减少 3 个，正确接受减少 {int(get('E1')['tp'])-int(prev['tp'])} 个。F1 差值及 95% 配对区间为 {bounds(ci('E0',ref='E1'))} 个百分点。这个对照中没有观察到明确的 F1 增益。",z=11.5,lead=18)
sec(528,'训练方法','原生 LoRA 与指针判别头')
wrap(554,'基础损失为标签平滑 0.08 的交叉熵，加权重 0.15 的同活动正负排序项。难例损失将该权重增至 0.20，并加入批内高分负例排序和负例惩罚，权重分别为 0.25、0.30。',z=11.5,lead=18)
wrap(623,'两种方案均从同一发布版 Kev 初始化。E1 与 E0 的训练数据哈希、顺序、种子 1228 和学习率 0.000012 一致。每轮 187 步，合计 374 步，更新 11,347,456 个参数。',z=11.5,lead=18)
note(688,69,'如何解读更高的 F1','早期 Kev 的 F1 达 63.96%，同时误收 60 / 220。若误收成本高，单看这个数字会高估它的实用性。',True)
finish()
head(3,'短程微调   /   03','难例、对比损失与真实候选的对照','从 E0 独立起跑。每种配置训练 80 步，以验证集在第 8、24、48、80 步中选点。表中每行都使用自己的常规验证阈值，按预定顺序排列。',blue)
sec(163,'短程方案在 715 篇上的表现','仅更新末层 MLP 的 LoRA 与原判别头')
ids=[n for n in A['main']['records']if n not in ('nli','old','loss','E0','E1')and not n.startswith('repeat_')]
def short(n):
 r=get(n);v=val(n)
 return [n,titles[n],r['step'],str(v['tp']),r['tp'],r['fp'],f2(r['f1']),f2(r['fpr'])]
winner=A['main']['short_winner']
table(181,[64,115,44,61,49,47,73,73],['编号','方案','步数','验证 TP','TP','FP','F1','误收率'],[short(n)for n in ids],rh=23.4,high=[ids.index(winner)+1],align=2,sz=10.4)
cfg=read(K/'runs/E7/train.json')['config']
sec(519,'组合方法的选取','绿色行为验证集选中的短程方案')
wrap(544,f"E7 每 8 步重算难度，以最高分的 {cfg['tail']}% 训练负例做排序，并采用双次随机失活。验证选中的 SFT 候选比例为 {cfg['ratio']}%。"+('E4 在验证集多找回了正确改写，组合保留对比损失。' if cfg['con']else 'E4 在验证集没能比短程对照多识别出正确改写，组合未加对比损失。'),z=11.2,lead=17)
a=get(winner);b=get('repeat_'+winner)
note(620,83,'换一个种子，保持入选步数不变',f"训练种子从 1229 改为 1230，重新用验证集定阈后，常规 E3 的 F1 从 59.96% 变为 60.22%，均误收 34 个。严格 E2 从 45.79% 变为 44.44%，均误收 15 个。两次运行不足以稳定估计方差。")
wrap(729,'主批次为 100 条。E3 和 E7 的高分负例排序还使用附加样本，R-Drop 需要两次前向。因此各方案步数一致，计算量有差别。',z=10.4,lead=15,col=muted)
finish()
head(4,'训练样本   /   04','SFT 候选从哪里来','现有 Qwen3-4B SFT 第 3 轮检查点只离线生成训练材料。Kev 训练和推理均不接收该模型的隐藏状态、打分或参数。')
sec(160,'训练分区的 180 篇文本','120 篇真实原文和 60 篇构造原文')
u=read(K/'sftdata/used.json');pair=rows(K/'sftdata/consensus.csv')
def row4(name,sel):
 vs=[r for r in pair if sel(r)]
 return [name,len(vs),*[sum(r['vote']==v for r in vs)for v in 'YNXD'],sum(r['status']=='ok'for r in vs)]
table(180,[138,61,62,61,65,65,74],['配对方式','总数','接受','拒绝','错配','分歧','入池'],[row4('原程序对齐',lambda r:r['origin']=='official'),row4('补充配对',lambda r:r['origin']=='supplemental'),row4('合计',lambda r:True)],rh=26,high=[3])
wrap(313,'共生成 60,563 个词元，没有触及长度上限。5 篇未通过有效性检查，110 篇产生异名候选。补充配对仅针对已匹配人物，跳过占用的节点，保持原有对齐顺序。两次复核都只看原文与候选。',z=11.6)
sec(394,'按类别有放回抽样','每个训练步各 50 条正例、负例')
def e5(n):
 r=get(n);t=read(K/f'runs/{n}/train.json')
 return [str(t['config']['ratio'])+'%',t['real_draws'],t['seen_real'],t['seen'],r['step'],f2(r['f1']),f2(r['fpr'])]
table(411,[77,89,86,72,56,73,73],['SFT 比例','抽取次数','不同候选','不同样本','步数','泛化 F1','误收率'],[e5(n)for n in ['C','E5_30','E5_50','E5_70','E5_100']],rh=25)
wrap(591,f"去除重叠、重复及无明确共识的样本后，{u['docs']} 篇提供 {u['counts'][1]} 条正例和 {u['counts'][0]} 条负例。表中次数与去重数统计完整 80 步，分数来自验证入选步。不同样本包括预先构造的训练对。",z=11.3,lead=18)
note(662,93,'高比例意味着重复使用小样本','SFT 候选指模型实际输出，原文本身可能是构造的。生成所用文本来自原 SFT 训练分区，模型可能记住过其中内容。抽样比例还会改变匹配正负对的比例，不能把全部差异归因于候选是否真实。',True)
finish()
head(5,'SFT   /   05','现有 SFT 的整链抽取结果','按原评测程序严格计分。共 715 篇公开材料，合计命中 3,464 项，预测 16,459 项，参考 17,759 项。下表不使用 Kev 的改写判断。',blue)
sec(166,'按分区核算','按事实计数的 micro-F1')
def sr(r,field):
 return [r[field],r['已评篇数']+' / '+r['计划篇数'],*[fmt(r[x])or '—'for x in ('整体F1','活动名称F1','有向相邻边F1')]]
table(184,[154,92,87,92,101],['分区','已评 / 计划','整体','活动名称','有向相邻边'],[sr(r,'范围')for r in S[:4]],rh=25,high=[1])
sec(344,'按文体核算','全数据集八类')
table(361,[154,92,87,92,101],['文体','已评 / 计划','整体','活动名称','有向相邻边'],[sr(r,'文体')for r in S[5:13]],rh=25,high=[6])
wrap(616,'篇数最多的两类是人物行程新闻与个人游记。远程联系与转述的整体 F1 最高，但仅有 50 篇。现代个人生活日记和社交媒体长帖均无已评样本，另有 35 篇个人游记未评。',z=11.5)
note(673,83,'覆盖范围与置信区间','公开篇目的整体 micro-F1 为 20.25%，按篇重采样的 95% 区间为 19.16% 至 21.34%。335 篇受限材料缺少可用的授权解压文件。参考由模型预标注，仅部分经过复核。')
finish()
head(6,'泛化   /   06','同一套判断规则在各文体上的表现','表内只计两次复核一致的正负例。误收按该类负例计算。明显错配的放行数单列，有些文体样本很少，单个误判就会明显改变百分比。',blue)
def gr(n,g):
 return next(x for x in G if x['method']==n and x['budget']=='main'and x['split']=='all_cross'and x['dimension']=='book'and x['group']==g)
sec(165,'常规验证工作点','NLI 与 '+choose()+' 使用各自验证阈值')
def pg(g):
 a=gr(choose(),g);b=gr('nli',g)
 return [g,a['yn'],f2(b['f1']),f2(a['f1']),a['fp']+' / '+a['neg'],a['wrong']+' / '+a['wrong_n']]
table(184,[137,59,77,76,88,89],['文体','共识','NLI F1','Kev F1','误收 / 负例','放行 / 错配'],[pg(r['文体'])for r in S[5:11]],rh=26)
sec(405,'分区结果','历史测试与泛化分开')
def splitrow(p,label):
 a=get(part=p);b=get('nli',part=p)
 return [label,a['n'],a['yn'],f2(b['f1']),f2(a['f1']),f2(a['fpr']),delta(a,b)]
table(424,[112,51,56,78,75,72,82],['样本来源','异名','共识','NLI F1','Kev F1','误收率','差值 / 点'],[splitrow(p,n)for p,n in [('external','原泛化 200 篇'),('public','补充 515 篇'),('all_cross','公开合并'),('test','历史 261 篇')]],rh=25,high=[3])
def replay(m,metric='overall'):
 return next(r for r in rp if r['dimension']=='overall'and r['method']==m and r['variant']=='name_only'and r['metric']==metric)
rp=rows(K/'cross_replay.csv')
sec(592,'对固定 SFT 输出进行诊断性重计分')
wrap(618,f"仅把模型通过且 AI 双票均认可的改写额外计入名称命中，保持人物、边和其他项及分母不变。NLI 增加 {replay('nli_confirmed')['added']} 项，整体 F1 为 {f2(replay('nli_confirmed')['f1'])}。{choose()} 增加 {replay(choose()+'_confirmed')['added']} 项，整体 F1 为 {f2(replay(choose()+'_confirmed')['f1'])}。",z=11.5,lead=18)
note(688,69,'实际抽取结果没有改变','重计分依赖事后复核标签。SFT 的严格成绩仍为 20.25%。Kev 只判断已对齐的名称，漏抽的活动、错配的人物和缺失的边仍需单独解决。',True)
finish()
head(7,'验证   /   07','如何复核这轮实验','评测单元为原程序已配对、名称不完全一致的活动。整链抽取质量与改写判定能力分别计量，指标的分母不同。')
sec(164,'01    训练与阈值')
wrap(190,'在 211 对验证样本上选择模型和阈值。含 100 个正确改写、35 个错误候选、54 个明显错配，以及 22 个分歧或存疑。要求误收率和错配放行率分别不超过验证上限。先最大化正确接受数，再减少误收、错配放行和训练步数。')
wrap(266,'常规和严格的验证上限为 10% 和 5%，对应最多 3 个和 1 个误收。中间档仅把常规模型的验证上限改为 7.5%，容许 2 个误收，用于敏感性分析。测试结果不参与选阈值。')
sec(336,'02    标签与区间')
wrap(362,'泛化 715 篇中有 350 篇出现异名活动，共 841 对。来自 286 篇的 342 对接受和 220 对拒绝构成主分母。另有 223 对明显错配、53 对分歧和 3 对存疑。两次 AI 复核可能有共同偏差。')
wrap(426,'F1 = 2TP / (2TP + FP + FN)。误收率 = FP / (FP + TN)。按篇配对重采样 10,000 次估计差值区间，未校正多重比较。历史测试按来源组重采样。评估集在前几轮已分析过，本轮结果仍需新样本复验。')
sec(498,'03    计算一致性')
ex=[read(K/'export'/b/'verification.json')for b in ['main','mid','tight','E8']]
table(516,[130,100,93,109,94],['导出工作点','验证对数','评估对数','最大分差偏移','判定翻转'],[[tag,v['dev'],v['held'],v['maxdiff'],v['mismatches']]for tag,v in zip(['常规','中间','严格','补充 E8'],ex)],rh=24)
wrap(661,'缓存只覆盖冻结层。缩短末层矩阵曾产生最高 0.0625 的验证分差偏移。评估恢复原批量形状后核对原模型，再使用导出的 LoRA 和原判别头从原文完整重算。同权重的阈值共用一次完整前向。',z=11.2,lead=17)
wrap(725,'离线复核可打开 review.html 和两份中文 Kev 结果表。训练参数、评分文件、分组区间、权重校验与复现命令见实验目录内 README.md。',z=11.2,lead=17,col=green,f='B')
finish()
head(8,'补充   /   08','负例惩罚与校准的独立检查','本页方案在查看 E1 至 E7 结果后追加。沿用已分析过的评估样本，所有新增阈值都来自验证或额外训练分区负例，不作为独立确认。',blue)
S8=rows(K/'E8/metrics.csv');Q=rows(K/'calibration/metrics.csv')
sec(161,'E8 同时惩罚两组中最难的负例')
wrap(187,'在一次更新中使用全部 1,492 条构造样本和 162 条真实 SFT 候选。两组分类损失各占一半，保留配对排序，分别对组内得分最高的 10% 负例加惩罚。用验证集低误收区间的排序面积选中第 80 步。',z=11.4,lead=18)
def exrow(m):
 a,b=[next(x for x in S8 if x['method']==m and x['policy']==pol and x['split']=='all_cross')for pol in ['ordinary','midpoint']]
 return [m,f2(a['f1']),a['fp'],f2(b['f1']),b['fp'],f2(b['fpr'])]
table(253,[101,90,78,91,85,81],['模型','常规 F1','常规 FP','中点 F1','中点 FP','中点误收率'],[exrow(n)for n in ['nli','E0','E3_10','E8','E8_repeat']],rh=24,high=[4])
wrap(424,'中点法取验证负例降序第 3 与第 4 个分数的中点，对明显错配取第 5 与第 6 个分数的中点，再取两者较高值。E8 的误收由 41 降至 29，仍超过 22。换种子后仍误收 29 个。',z=11.3,lead=18)
sec(497,'补充校准只用于未训练过这批候选的 E0 和 E3')
wrap(523,'将 73 个 SFT 负例与 35 个原验证负例合并，取升序第 99 个分数作为严格下界，并保留原常规阈值作为最低要求。两组负例的来源不同，不能保证泛化误收率。',z=11.3,lead=18)
calrows=[x for x in Q if x['split']=='all_cross'and x['method']!='nli']
table(577,[90,118,63,63,94,98],['方案','分差阈值约为','TP','FP','F1','误收率'],[[a['method'],f"{float(a['threshold']):.6f}",a['tp'],a['fp'],f2(a['f1']),f2(a['fpr'])]for a in calrows],rh=24)
note(678,78,'校准结果与建议','E3 扩展校准后的 F1 为 45.12%，误收 15 个。若误收预算为 22 个，建议先用主实验严格 E2 离线复核。下一步应增加独立负例和人工标注，再验证收益。')
finish()
c.save()
print(out)

