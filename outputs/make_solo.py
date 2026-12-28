from pathlib import Path
import csv,json,sys,os,re,math
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics as pm
from reportlab.pdfbase.ttfonts import TTFont
base=Path(__file__).resolve().parent
K=base/'kev_solo'
dest=base.parent/'output/pdf';dest.mkdir(exist_ok=True,parents=True)
pre='--draft' in sys.argv
out=base.parent/'tmp/pdfs/kev/draft.pdf' if pre else dest/'Kev单模型微调与损失消融.pdf'
W=612;H=824;L=43;R=W-L;D=R-L
navy='#132D47';green='#006D69';blue='#26599A';warm='#AC4721';muted='#496178';lit='#D4E0E6';tint='#EEF4F7';mint='#E2F3EF';pale='#FFF1E8';white='#FFFFFF'
for f,n in [('D','Deng'),('B','Dengb'),('N','arial'),('NB','arialbd')]:pm.registerFont(TTFont(f,f'C:/Windows/Fonts/{n}.ttf'))
c=canvas.Canvas(str(out),pagesize=(W,H))
c.setTitle('Kev 单模型微调与损失消融');c.setAuthor('RYX 实验记录')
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
 line(L,777,R);text(L,796,'Kev-0.8B     /     单模型判定      ·      活动名称复核',9,muted,'D')
 text(R,796,f'{p:02d}    /    06',9.5,muted,'NB',True)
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

titlemap={'nli':'单向 NLI','v2':'上轮纯 Kev','loss':'仅换损失','hard':'新损失与难例','layers':'分层微调'}
def pc(x):return pct(x,2)
def dp(x):return f'{float(x):+.2f}'
def num(x):return f'{float(x):.2f}'
def frac(r,a,b):return r[a]+' / '+r[b]
def gain(a,b):return 100*(float(a)-float(b))
def maininfo():
 global locked,main,tight,metrics,areas,paired,ma,ti,nli,old,primary,second
 locked=read(K/'locked.json');main=locked['main']['choice'];tight=locked['tight']['choice']
 metrics={(r['budget'],r['split'],r['method']):r for r in rows(K/'metrics.csv')}
 areas={(r['budget'],r['group'],r['method']):r for r in rows(K/'groups.csv') if r['split']=='all_cross' and r['dimension']=='book'}
 paired={(r['budget'],r['split'],r['method'],r['baseline'],r['metric']):r for r in rows(K/'paired.csv')}
 ma=metrics['main','all_cross',main];ti=metrics['tight','all_cross',tight]
 nli=metrics['main','all_cross','nli'];old=metrics['main','all_cross','v2']
 primary=titlemap[main];second=titlemap[tight]
def interval(r):return dp(r['lo_pp'])+' 至 '+dp(r['hi_pp'])


maininfo()
head(1,'第三次实验    /    结论','纯 Kev 比 NLI 多识别 76 对正确改写','在 715 篇公开材料中，562 对异名活动有一致的接受或拒绝判断。常规档的接受类 F1 提升 22.03 个百分点，代价是多误收 19 对。全程只用 Kev 做判定，NLI 单独计分。')
for i,(name,x,cc) in enumerate([('单向 NLI',nli,navy),('上轮纯 Kev',old,blue),('本轮纯 Kev',ma,green)]):
 sx=L+i*179;rect(sx,160,168,101,mint if i==2 else tint)
 text(sx+12,183,name,11,cc,'B')
 text(sx+12,217,pc(x['f1']),24,cc,'NB')
 text(sx+12,244,'误收 '+x['fp']+' / 220    ·    '+pc(x['fpr']),10.6,navy,'D')
sec(298,'先按验证集选择，再在各分区评估','常规档接受类 F1  ·  区间单位为百分点')
grid=[]
for s,n in [('test','历史测试'),('external','跨来源留出'),('public','公开补充'),('all_cross','泛化合计')]:
 a=metrics['main',s,'nli'];v=metrics['main',s,main]
 grid.append([n,v['yn'],pc(a['f1']),pc(v['f1']),dp(v['delta_vs_nli_pp']),interval(paired['main',s,main,'nli','f1'])])
table(317,[101,59,81,80,70,135],['分组','共识对','NLI','纯 Kev','差值','配对 95% 区间'],grid,25.5,[4])
wrap(470,'泛化合计涵盖跨来源留出 200 篇和公开补充 515 篇。区间按篇配对重采样一万次，历史测试按来源组抽样。这些样本上轮已评估，复核票来自 AI，区间未校正多重比较。',z=10.9,col=muted,lead=16.6)
sec(535,'同一套权重，两个使用条件')
wrap(562,'常规档取第 1 轮扩充训练的权重，分差至少 1.3125 时接受。与上轮纯 Kev 相比，误收从 60 对减至 30 对，正确接受从 189 对减至 157 对。精确率提高 8.05 个百分点，F1 降低 4.60 个百分点。',z=11.1,lead=17)
wrap(624,'严格档把阈值提高到 2.640625，正确接受 99 对，误收 14 对，F1 为 43.52%。与常规 NLI 相比提升 6.19 个百分点。若对 NLI 也施加相同的严格验证约束，NLI 为 32.37%，差值为 +11.15 个百分点。',z=11.1,lead=17)
note(690,75,'常规档仍未达到 10% 的误收率目标','常规档误收率为 13.64%，严格档为 6.36%。两档都没能同时满足“比常规 NLI 高至少 10 个百分点”和“误收率不超过 10%”。不建议直接替换线上评分。',True)
finish()


head(2,'结果    /    微调消融','哪一步改善了判定','各行使用自己的验证阈值。F1 以“可接受”为正类。误收率按 220 对负例计算，误拒率按 342 对正例计算。明显错配的 223 对单独计数。')
extra={r['budget']:r for r in rows(K/'head/metrics.csv') if r['split']=='all_cross'}
sec(172,'常规阈值下的泛化合计','绿色标出按验证集规则选中的新方案')
grid=[]
for name,label in list(titlemap.items())+[('head','仅判别头 · 补充')]:
 r=extra['main'] if name=='head'else metrics['main','all_cross',name]
 grid.append([label,r['tp'],r['fp'],pc(r['fpr']),pc(r['frr']),pc(r['f1']),pc(r['auc']),r['wrong']])
table(191,[117,52,44,70,68,68,61,46],['方法','真阳性','误收','误收率','误拒率','接受 F1','AUC','错配'],grid,24.5,[list(titlemap).index(main)+1])
wrap(388,'从上到下，先替换旧版损失，再增加训练难例，最后冻结底部 12 层 LoRA 并分组设学习率。补充组从上轮纯 Kev 出发，只训练判别头，单独评估，不参与前三组排名。',z=10.9,lead=16.8,col=muted)
sec(452,'如果把误收限制在相同范围','曲线是事后排序诊断，未用于选择部署阈值')
curve=rows(K/'roc.csv');sx=L+28;sy=494;sw=225;sh=151
pal={'nli':'#7B8794','v2':blue,main:green,'head':warm}
for i in range(5):
 yy=sy+i*sh/4;line(sx,yy,sx+sw,lit,.65);text(sx-5,yy+3,f'{60-15*i}%',8,muted,'N',True)
for i in range(5):
 xx=sx+sw*i/4;text(xx-(5 if i else 2),sy+sh+14,f'{i*5}%',8.5,muted,'N')
text(sx,sy-11,'召回率',9.5,muted,'D');text(sx+sw,sy+sh+30,'误收率',9.5,muted,'D',True)
for tag,col in pal.items():
 pts=[(float(r['fpr']),float(r['tpr']))for r in curve if r['method']==tag and r['budget']=='main']
 tr=c.beginPath();tr.moveTo(sx,H-(sy+sh))
 for (a0,b0),(a,b1) in zip(pts,pts[1:]):
  if a>.2:
   b1=b0+(b1-b0)*(.2-a0)/(a-a0);a=.2
   tr.lineTo(sx+sw*a/.2,H-(sy+sh*(1-b1/.60)));break
  tr.lineTo(sx+sw*a/.2,H-(sy+sh*(1-b1/.60)))
 c.setStrokeColor(HexColor(col));c.setLineWidth(1.7 if tag==main else 1.2)
 c.drawPath(tr,stroke=1,fill=0)
rk={(r['method'],r['stat']):r for r in rows(K/'ranking.csv') if r['budget']=='main' and r['baseline']=='nli'}
left=L+281
for i,(tag,name)in enumerate([('nli','单向 NLI'),('v2','上轮 Kev'),(main,'本轮常规'),('head','仅判别头')]):
 yy=534+i*27;line(left,yy-4,left+14,pal[tag],2.5);text(left+20,yy,name,10.7,navy,'B')
 for j,k in enumerate(['recall5','recall10']):text(left+159+80*j,yy,pct(rk[tag,k]['value']),10.7,navy,'N',True)
text(left,503,'最多误收',10.4,muted,'B')
text(left+159,503,'11 对',10.4,muted,'B',True);text(left+239,503,'22 对',10.4,muted,'B',True)
line(left,513,R)
wrap(648,'右表列出相同误收上限下能达到的召回率。同分样本整组计入，未拆分。',w=R-left,x=left,z=10,lead=15.5,col=muted)
wrap(713,'最多误收 22 对时，本轮召回率比 NLI 高 9.06 个百分点，配对 95% 区间为 -3.75 至 +20.94，尚不足以确定同等误收下有稳定提升。AUC 表示正例排在负例前的概率，同分计半。',z=10.7,lead=16.5,col=muted)
finish()


head(3,'训练    /    损失函数','让 Kev 更重视高分错误','推理结构保持原样。Kev 看原文窗口、行动人、参考名和候选名，经原生判别头计算一次。分数 s 等于“接受”与“拒绝”两个 logit 之差，达到阈值就接受。',blue)
sec(173,'同一个活动，正确改写和高相似错误各一条','训练来源  ·  sol_06_05_00')
rect(L,194,D,109,tint)
for j,(label,value,col)in enumerate([('参考名','sketching plants',navy),('正确改写','Drew plant studies in the island conservatory',green),('错误描述','Sketched the kite at the island conservatory',warm)]):
 y=217+31*j;text(L+13,y,label,10.6,col,'B');text(L+94,y,value,11.1,col,'N')
 if j<2:line(L+12,y+10,R-12)
wrap(328,'负例保留了“画草图”的动作，却把植物换成风筝。新增 409 组中，313 组负例与参考名的英文词集合重合度高于正例。正例平均 10.77 词，负例平均 10.46 词。',z=11.2,lead=17)
sec(395,'损失如何改变','每批最多四个活动，每个活动的正负例一起更新')
grid=[
 ['平滑交叉熵','1.00','1.00','平滑系数 0.08，抑制过度自信。'],
 ['同活动排序','0.15','0.20','希望正例分数比同活动负例至少高 1。'],
 ['高分负例排序','0','0.25','批内最高分负例与所有正例比较，目标间隔 1.75。'],
 ['负例代价','0','0.30','额外压低每个负例的分数，目标低于 -0.5。']]
table(413,[115,53,53,305],['分量','旧权重','新权重','每一项的作用'],grid,29,align=4,sz=10.3)
wrap(584,'设正确与错误名称分数为 p 和 n，h 是当前批次中分数最高的负例。把每项用 softplus 平滑并取均值。最后一批不足四组时，同样使用其中最高的负例。',z=11.1,lead=17.5)
rect(L,638,D,57,mint)
text(L+12,661,'L  =  CE  +  0.20 mean softplus(1 + n - p)  +  0.25 mean softplus(1.75 + h - p)',11,green,'NB',mx=D-24)
text(L+12,681,'       +  0.30 mean softplus(n + 0.5)',11,green,'NB')
wrap(725,'旧损失与历史代码逐项校验。新损失在 1 至 4 组的批次上通过数值梯度、顺序置换与共同分数平移检查。训练损失的尺度已经改变，不能仅凭损失值高低判断新旧模型优劣。',z=10.7,lead=16.8,col=muted)
finish()


head(4,'训练    /    数据与参数','只改变训练方式，推理仍用原生判别头','前三组均从发布的 Kev-0.8B 权重独立启动，保留相同的 196 词窗口、原始判别头和秩 16 的 LoRA。每次推理仅需一个检查点。',blue)
sec(172,'训练数据与可训练参数')
op=read(K/'layers/optimizer_groups.json')
exps={'v2':base/'kev_v2/run/log.json',**{m:K/m/'log.json'for m in ['loss','hard','layers']}}
grid=[]
for tag,f in exps.items():
 a=read(f);epochs=a['epochs'];params=a['trainable'] if tag!='layers'else op['updated']
 grid.append([titlemap[tag],f"{a['train']:,}",f'{params:,}',str(sum(x['updates']for x in epochs)),f"{sum(x['train_sec']for x in epochs):.0f}",f"{max(x['peak_mib']for x in epochs)/1024:.2f}"])
table(191,[108,71,106,66,88,87],['试验','样本','更新参数','步数','训练秒数','峰值 GiB'],grid,25.5)
wrap(343,'扩充组保留旧版 674 条，另从训练分区选取 409 个活动构造 818 条，并排除 10 个重复活动。新增例中 281 组能在窗口中逐字找到参考名。其余含概括或改写，未逐一人工确认。',lead=17.3,z=11)
wrap(392,'统一学习率为 0.000012。分层组冻结底部 12 层的 LoRA，随后 6 层用 0.6 倍，顶部 6 层用 1 倍，判别头用 1.8 倍。逐张量核对了底部 186 个 LoRA 张量。优化器为 AdamW，种子 1228。',lead=17.3,z=11)
sec(464,'仅用原验证集定阈值和轮次','100 对接受、35 对拒绝、54 对明显错配')
grid=[]
for name in titlemap:
 q=locked['main']['records'][name];r=locked['tight']['records'][name]
 grid.append([titlemap[name],str(q['epoch']) if name!='nli'else '—',f"{q['threshold']:.5g}",str(q['tp'])+' / '+str(q['fp']),pc(q['f1']),str(r['epoch'])if name!='nli'else '—',pc(r['f1'])])
table(484,[103,52,86,75,77,65,68],['方法','轮次','常规阈值','TP / FP','常规 F1','严格轮次','严格 F1'],grid,24,[list(titlemap).index(main)+1])
wrap(652,'常规与严格分别要求验证集的误收率和错配放行率不超过 10% 和 5%。先减少误拒，再减少误收、错配放行，最后优先早轮。在三个新方案里选优，NLI 和上轮 Kev 只作对照。',z=10.9,lead=16.5)
wrap(719,'表中阈值仅供阅读，部署使用未舍入原值。验证集负例较少，阈值在新来源上可能偏移。所有方案都使用同一套原始配对和复核票。',z=10.6,lead=16,col=muted)
finish()


head(5,'泛化    /    分文体复核','把名称复核与整链抽取分开看','本次沿用 715 篇公开文本的真实 SFT 输出，共得到 841 对非字面匹配。两次 AI 复核一致判为接受或拒绝的有 562 对，涉及 286 篇。',blue)
sec(171,'按文体比较接受类 F1','本轮对应常规约束入选的纯 Kev')
genres=sorted({k[1] for k in areas},key=lambda g:-int(areas['main',g,main]['yn']))
grid=[]
for g in genres:
 a=areas['main',g,'nli'];u=areas['main',g,'v2'];v=areas['main',g,main]
 grid.append([g,frac(v,'pos','neg'),pct(a['f1']),pct(u['f1']),pct(v['f1']),frac(v,'fp','neg')])
grid.append(['公开合计',frac(ma,'pos','neg'),pct(nli['f1']),pct(old['f1']),pct(ma['f1']),frac(ma,'fp','neg')])
table(191,[122,85,74,80,78,87],['文体','正例 / 负例','NLI','上轮 Kev','本轮 Kev','误收 / 负例'],grid,25,[7])
wrap(416,'人物行程新闻与个人游记共 480 对，占共识样本的 85.4%。事故调查报告和行程预告仅有 10 对和 9 对。另有 335 篇加密材料未测，包括 35 篇游记、150 篇日记与 150 篇社交媒体长帖。',z=10.9,lead=17)
sec(486,'换用名称复核后，整链评分会怎样变化','固定原始预测，按活动实例核对相邻边')
replay={(r['method'],r['metric']):r for r in rows(K/'cross_replay.csv')if r['dimension']=='overall' and r['variant']=='name_instance'}
grid=[]
for m,label in [('strict','不放行异名'),('nli','单向 NLI'),('v2','上轮纯 Kev'),(main,'本轮常规'),(tight+'_tight','本轮严格')]:
 z=replay[m,'overall'];support=z if m=='strict'else replay[m+'_confirmed','overall']
 grid.append([label,z['added'],pc(z['f1']),support['added'],pc(support['f1'])])
table(505,[116,88,100,112,110],['方案','放行对数','复算整体 F1','双票支持对数','仅计双票支持 F1'],grid,23,[4])
wrap(670,'SFT 原始严格整体 F1 为 20.25%，按实例核边后基线略有变化。放行错误也可能抬高复算分数，因此另列仅保留两票均接受的诊断结果。这一步依赖事后复核。',z=10.9,lead=16.8)
wrap(732,'未纳入二分类的 279 对包括 223 对明显错配、53 对分歧与 3 对存疑。AI 复核可能存在共同偏差。原文、判定和分数见离线复核页。',z=10.6,lead=15.8,col=muted)
finish()


head(6,'补充    /    判别头与实例','只更新 Kev 原有的判别头','固定上轮纯 Kev 第 1 轮主干与 LoRA，在相同的 1,492 条样本上更新 524,800 个判别头参数。补充试验与前三组分别选步数、分别报告，推理只使用各自的一套权重。')
sec(172,'用全部训练负例找出最难的 75 个','每一步重新按分数排序')
wrap(198,'缓存 Kev 隐状态。每步将 746 个负例中得分最高的 10% 与所有正例比较。平滑交叉熵以外，同活动排序和高分负例排序的权重为 0.15 和 0.35，间隔为 1 和 1.5。学习率取 0.00003，按验证集在第 5、15、30、60 步中选择。',z=11.1,lead=17)
hr=read(K/'head/locked.json')
grid=[]
for key,n in [('main','常规'),('tight','严格')]:
 x=extra[key];q=hr[key]
 grid.append([n,x['step'],str(x['threshold']),pc(q['f1']),pc(x['f1']),pc(x['fpr']),pc(x['frr'])])
table(263,[64,51,87,79,82,82,81],['约束','步数','分差阈值','验证 F1','泛化 F1','误收率','误拒率'],grid,26)
wrap(367,'使用上轮权重恢复原分批，验证分数完全复现。改为验证集单独分批时，211 对中有 39 对分数出现浮点差异，最大为 0.078125，按原阈值没有判定翻转。',z=10.7,col=muted,lead=16.4)
sec(430,'回看常规档为什么会改判','以下为主试验，按编号可在 review.html 中核对')
examples=[
 ('X0572','拦下活动合并','参考只写会见总统，候选还加入联合记者会。两次复核均拒绝，旧版误收，本轮正确拒绝。'),
 ('X0908','保留忠实改写','参考是睡在车里，候选补充持续一周及原因。两次复核均接受。NLI 拒绝，本轮常规档接受，严格档拒绝。'),
 ('X0138','误拒可证的补充','候选在提起集体诉讼之外补充法院名称。两次复核均接受。旧版接受，本轮两档均拒绝。'),
 ('X0461','午餐与晚餐混淆','参考是私人午餐，候选换成了与总统夫妇共进晚餐。两次复核均拒绝。本轮常规档误收，严格档拦下。')]
for i,(code,title,body)in enumerate(examples):
 y=449+i*70
 if i%2==0:rect(L,y,D,66,tint)
 text(L+11,y+22,code,11,green,'NB');text(L+11,y+44,title,10.5,navy,'B')
 wrap(y+21,body,x=L+123,w=D-135,z=10.8,lead=16,limit=3)
wrap(753,'离线复核只展示实验记录。原文与参考来自跨文体测试资料，逐篇来源和许可随实验包保留。',z=10.3,col=muted)
finish()

c.save()
print(out)

