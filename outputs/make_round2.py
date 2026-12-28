from pathlib import Path
import csv,json,sys,os,re,math
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics as pm
from reportlab.pdfbase.ttfonts import TTFont
base=Path(__file__).resolve().parent
K=base/'kev_v2';S=base/'cross_all/scores'
dest=base.parent/'output/pdf';dest.mkdir(exist_ok=True,parents=True)
pre='--draft' in sys.argv
out=base.parent/'tmp/pdfs/kev/draft.pdf' if pre else dest/'Kev二轮优化与SFT分文体评估.pdf'
W=612;H=824;L=43;R=W-L;D=R-L
navy='#132D47';green='#006D69';blue='#26599A';warm='#AC4721';muted='#496178';lit='#D4E0E6';tint='#EEF4F7';mint='#E2F3EF';pale='#FFF1E8';white='#FFFFFF'
for f,n in [('D','Deng'),('B','Dengb'),('N','arial'),('NB','arialbd')]:pm.registerFont(TTFont(f,f'C:/Windows/Fonts/{n}.ttf'))
c=canvas.Canvas(str(out),pagesize=(W,H))
c.setTitle('Kev 二轮优化与 SFT 分文体评估');c.setAuthor('RYX 实验记录')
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

sm={(r['dimension'],r['group']):r for r in rows(S/'groups.csv')};overall=sm['overall','all']
genres=sorted([g for d,g in sm if d=='genre'],key=lambda k:-float(sm['genre',k]['overall_f1']))
cov={r['genre']:r for r in rows(S/'coverage.csv')}
def delta(x,b):return 100*(float(x)-float(b))
def pp(x):return f'{float(x):+.1f}'
def pair(n,d):return str(n)+' / '+str(d)


m={(r['split'],r['method']):r for r in rows(K/'metrics.csv')}
b={(r['split'],r['method'],r['metric']):r for r in rows(K/'paired.csv') if r['baseline']=='nli'}
gg={(r['group'],r['method']):r for r in rows(K/'groups.csv') if r['dimension']=='book' and r['split']=='all_cross'}
ac={r['method']:r for r in rows(K/'auc_comparison.csv') if r['split']=='all_cross'}
names=dict(nli='单向 NLI',nli_both='双向 NLI',kev1='初版 Kev · 第 1 轮',kev_v2='重训 Kev',qwen_pair='双向 Qwen',fusion='初版 Kev 加权',v2_pair='重训 Kev 加权',blend='三路加权',guard_qwen='仅要求 Qwen 均通过',guard='初版 Kev 联合判定',guard_v2='重训 Kev 联合判定',guard_tight='严格联合 · 探索')
rep={(r['method'],r['metric']):r for r in rows(K/'cross_replay.csv')if r['dimension']=='overall' and r['variant']=='name_instance'}
def ci(split,method,metric='f1'):
 t=b[split,method,metric];return pp(t['lo_pp'])+' 至 '+pp(t['hi_pp'])
def stat(split,method,metric):return pct(m[split,method][metric],2)
focus='guard_v2'
r=m['all_cross',focus];ref=m['all_cross','nli']

head(1,'第二次实验    /    结论','重训 Kev 配合双向复核，F1 提升 24.01 个百分点','泛化材料中有 562 对异名活动获得一致的接受或拒绝判断。与单向 NLI 相比，联合判定多识别 80 对正确改写，也多放过 11 对错误名称。')
for i,(title,n,desc,col)in enumerate([
 ('单向 NLI','37.33%','误收 11 / 220',navy),
 ('重训 Kev 联合判定','61.33%','误收 22 / 220',green),
 ('严格联合判定 · 探索','50.00%','误收 12 / 220',blue)]):
 x=L+i*179;rect(x,161,168,95,mint if i==1 else tint)
 text(x+12,183,title,11,col,'B');text(x+12,217,n,23.5,col,'NB')
 text(x+12,241,desc,10.5,muted)
sec(294,'常规联合判定能否跨分区复现','接受类 F1  ·  差值及区间单位为百分点')
grid=[]
for sp,title in [('test','历史测试'),('external','跨来源留出'),('public','公开补充'),('all_cross','泛化合计')]:
 a=m[sp,'nli'];v=m[sp,focus];grid.append([title,v['yn'],pct(a['f1'],2),pct(v['f1'],2),pp(v['delta_f1_pp']),ci(sp,focus)])
table(313,[103,60,77,78,71,137],['样本','共识对','NLI','联合判定','提升','配对 95% 区间'],grid,26.5,[4])
wrap(470,'历史测试已经用于前期诊断，单独列示。泛化合计仅合并跨来源留出与公开补充，按 286 篇有共识样本的文本配对重采样。联合判定在留出组误收 3/44，在补充组误收 19/176（10.80%），超过 10% 目标。',z=10.8,col=muted,lead=16.3)
sec(535,'如何使用这两个方案')
wrap(563,'常规方案使用第 1 轮重训 Kev。先要求接受与拒绝的分数差至少为 1.4375，再由 Qwen3-4B 交换名称次序判断两次，两次同意才接受。与 NLI 相比，误拒率从 76.32% 降至 52.92%，误收率从 5.00% 升至 10.00%。',z=11.1,lead=17)
wrap(628,'更看重误收时，探索方案使用事先按验证集 5% 误收约束选出的第 2 轮权重和 3.25 阈值，再做相同复核。合计误收率 5.45%，F1 提升 12.67 个百分点，区间为 +5.76 至 +19.64。该组合在看到主结果后补做，需新样本验证。',z=11.1,lead=17)
note(690,74,'名称判断的提升不能直接换算成整链提升','这里的提升衡量名称复核。SFT 没有重训，715 篇原始提取的严格整体 F1 为 20.25%。另有 335 篇材料加密，本次未计入。',True)
finish()


head(2,'KEV    /    对照与消融','单模型与联合判定的取舍','NLI 基线使用 DeBERTa-v3-base，从参考名称单向判断候选名称是否成立。共 562 对泛化共识样本。误收率以 220 个负例为分母，误拒率以 342 个正例为分母。')
sec(171,'各方法在同一批样本上的表现','错配放行另计，共 223 对')
grid=[]
for tag,n in names.items():
 x=m['all_cross',tag]
 grid.append([n,x['tp'],x['fp'],pct(x['frr']),pct(x['fpr']),pct(x['f1'],2),pct(x['auc']),x['wrong_pair_accept']])
table(190,[133,43,43,64,64,65,59,55],['方法','正确接受','误收','误拒率','误收率','接受 F1','AUC','放行错配'],grid,21.1,[list(names).index(focus)+1])
wrap(481,'AUC 衡量正例分数高于负例的概率，同分计半。联合判定仅输出二值决策，未列 AUC。双向 NLI 取两次蕴含概率的较小值，双向 Qwen 对两次判断的对数几率求平均。',z=10.8,col=muted,lead=16.5)
sec(545,'风险约束能否迁移','下表仅使用 515 篇补充集中的 447 对共识样本')
grid=[]
for method in ['nli','kev_v2','v2_pair','blend']:
 a=m['public',method];z=m['public',method+'_strict']
 grid.append([names[method],pct(a['f1']),pct(a['fpr']),pct(z['f1']),pct(z['fpr'])])
table(563,[126,95,105,95,105],['方法','常规 F1','常规误收率','严格 F1','严格误收率'],grid,23.5)
wrap(706,'常规与严格分别在验证集把误收上限设为 10% 和 5%。三路加权的 F1 最高，但合计误收率达 33.64%。联合判定要求三次都通过。两者都须额外运行未加载 SFT 适配器的 Qwen3-4B，不能把提升全部归因于 Kev 重训。',z=10.8,col=muted,lead=16.5)
finish()


head(3,'KEV    /    逐类分析','主要收益来自游记与人物行程新闻','715 篇中有 350 篇能对齐出不同名称，共 841 对。两次 AI 判断一致的正负例共 562 对。其余 223 对明显错配、53 对分歧和 3 对存疑单列。')
sec(171,'哪些文体识别出了更多正确改写','误收列按 NLI、常规联合判定的次序列出')
grid=[]
for g in sorted(genres,key=lambda k:-int(gg[k,focus]['yn']))+['合计']:
 def get(tag):return gg[g,tag]if g!='合计'else m['all_cross',tag]
 a=get('nli');v=get(focus);h=get('guard_tight')
 grid.append([g,pair(v['pos'],v['neg']),pct(a['f1']),pct(v['f1']),pct(h['f1']),pair(a['fp'],v['fp'])])
table(191,[126,89,70,80,83,78],['文体','正例 / 负例','NLI F1','联合 F1','严格联合 F1','误收对数'],grid,25,[7])
wrap(411,'两大类合计占 480 / 562 对。行程预告的 3 对可接受改写均未被常规方案认出，且有 1 对误收。事故报告和预告样本各仅 10 对和 9 对，不宜用来判断稳定性。',z=10.8,col=muted,lead=16.4)
sec(472,'补充法院名称与遗漏关键动作','原始预测与双票结论可在复核页按 ID 检索')
wrap(498,'X0138  ·  参考为提起集体诉讼，候选补充了法院名称。两票均接受，NLI 拒绝，联合判定接受。',z=11.1,lead=17)
wrap(535,'X0280  ·  参考有开车和观察野生动物，候选只写了坐越野车。两票均拒绝，NLI 拒绝，联合判定误收。',z=11.1,lead=17)
sec(595,'固定预测后，整链评分变化多少','复算相邻边时同时核验人物、端点实例、方向与出行属性')
grid=[]
for tag,display in [('strict','仅按实例核对'),('nli','NLI'),('guard_v2','常规联合'),('guard_tight','严格联合')]:
 x=rep[tag,'overall'];y=rep[tag+'_confirmed','overall']if tag!='strict'else x
 grid.append([display,x['added'],pct(x['f1'],2),y['added'],pct(y['f1'],2)])
table(612,[116,83,103,110,114],['方案','放行对数','复算整体 F1','双票支持对数','仅计双票支持 F1'],grid,21.8,[3])
wrap(742,'复算改变评分规则，原始预测不变。实例对齐与原版按名称匹配边的方式略有差别。仅计双票支持需事后复核，不能直接用于在线判断。',z=10.4,lead=15.1,col=muted)
finish()


head(4,'SFT    /    分区与文体','715 篇公开材料的整体 F1 为 20.25%','原跨来源测试 200 篇与公开补充 515 篇分别评分。表内为严格匹配的整体 micro-F1，按事实计数合并。文体与来源有重合，分区差异不能单独归因于文体。',blue)
sec(174,'原测试与补充材料各自表现','每组用原始预测计算一次')
grid=[]
for g in genres+['现代个人生活日记','社交媒体长帖']:
 v=cov[g]
 def part(tag):
  r=sm.get(('partition_genre',tag+'|'+g));return pct(r['overall_f1'],2) if r else '—'
 r=sm.get(('genre',g))
 grid.append([g,pair(v['scored'],v['expected']),v['generalization'],part('generalization'),v['public'],part('public'),pct(r['overall_f1'],2) if r else '—'])
grid.append(['合计','715 / 1,050','200','19.96%','515','20.34%','20.25%'])
table(191,[113,78,54,75,56,74,76],['文体','已测 / 全部','原篇数','原测试 F1','补充篇数','补充 F1','合并 F1'],grid,25,[9])
wrap(462,'另有 335 篇加密材料，包含 150 篇日记、150 篇社交长帖和 35 篇游记。本次未获得恢复文件，缺失组用横线表示，均不计入分数。',z=10.7,col=muted,lead=16)
sec(517,'哪些字段最难抽取','严格字段 F1  ·  人物包含姓名与身份')
grid=[]
for g in genres+['合计']:
 r=sm['genre',g] if g!='合计' else overall
 grid.append([g]+[pct(r[key+'_f1'],2)for key in ['person','activity_name','time','edge_only']]+[pair(r['json_valid'],r['n'])])
table(534,[124,73,86,75,80,88],['文体','人物','活动名称','时间','相邻边','格式有效'],grid,23.5,[7])
wrap(739,'相邻边要求同一人物下两个活动名称及方向都正确。行程预告和取消类没有命中的边。名称即使是忠实改写，也可能在严格口径下失分。',z=10.5,col=muted,lead=15.8)
finish()


head(5,'SFT    /    错误与复算','行程预告漏抽最多，游记常见名称不符','在 680 篇非空参考中，101 篇输出有效空链，另有 15 篇格式无效。35 篇空参考中有 15 篇误报。这三种问题需要分别处理。',blue)
sec(173,'按文体定位漏抽与误报','空参考为零时不计算误报率')
grid=[]
for g in genres+['合计']:
 r=sm['genre',g] if g!='合计' else overall
 grid.append([g,pair(r['nonempty_missed'],r['nonempty']),pct(int(r['nonempty_missed'])/int(r['nonempty'])),pair(r['empty_false_positive'],r['gold_empty']) if int(r['gold_empty']) else '—',r['invalid'],pair(r['ref_nodes'],r['ref_edges'])])
table(190,[114,88,66,83,55,120],['文体','漏抽 / 非空','漏抽率','误报 / 空链','无效','参考节点 / 边'],grid,24,[7])
wrap(405,'漏抽只计有效空链。预告类在 41 篇非空参考中漏掉 23 篇，同时对 9 篇空参考误报 6 篇。游记没有整篇漏抽，名称 F1 仍只有 13.48%，复查应优先看活动边界、人物对应与改写。',z=11.1,col=muted,lead=17.5)
sec(466,'篇幅和链长','按参考链分组，篇幅和链长是两次独立切分')
parts=[('text_length','short','不超过 311 词'),('text_length','long','至少 312 词'),('long_chain','under5','每条链均少于 5 个节点'),('long_chain','5plus','最长链至少 5 个节点')]
grid=[]
for d,g,title in parts:
 r=sm[d,g];grid.append([title,r['n'],pct(r['overall_f1'],2),pct(r['overall_low'])+' 至 '+pct(r['overall_high']),r['invalid']])
table(484,[177,64,86,133,66],['分组','篇数','整体 F1','95% 区间','无效'],grid,24)
note(634,104,'整体复算与不确定性','按全部 715 篇合计，命中 3,464 项，预测 16,459 项，参考 17,759 项。精确率 21.05%，召回率 19.51%，F1 的 95% 区间为 19.16% 至 21.34%。按篇重采样 5,000 次，区间未反映参考标注误差、来源变化或多次解码波动。')
finish()


head(6,'方法    /    可复核性','训练、选择与复核范围','SFT 负责从正文提取人物与活动链。Kev、NLI 与双向 Qwen 只判断已经对齐的名称。所有预测和训练记录均来自本机运行，构造数据与真实预测分开保存。')
sec(168,'这次具体改了什么')
yy=186
for i,(a,b) in enumerate([
('训练对','从旧构造集保留 354 条，新增 320 条，覆盖施受互换、对象错误、无依据补充、合并动作及计划变事实等。每个目标一正一负，剔除重复事件和部分缺少地点证据的窗口。'),
('重训','从发布版 Kev-0.8B 的 LoRA 和判别头开始，窗口从 115 词增至 196 词。采用 0.08 标签平滑，在交叉熵上加权 0.15 的成对排序损失，直接比较接受与拒绝的 logit 差。'),
('选择','只用原验证集 100 个正例、35 个负例。在误收率不超过 10% 时，优先减少误拒，其次减少误收，最后选更早的轮次。另报 5% 约束，验证风险上限不保证能迁移。'),
('复核','同一人物下按原算法对齐节点，取名称不完全一致的候选。两次独立 AI 判断同意接受或拒绝才计分。共识可能有共同偏差。泛化数据也只有部分参考标签经过语义复核。')]):
 if i%2==0:rect(L,yy,D,57,tint)
 text(L+10,yy+22,a,11.5,green,'B');wrap(yy+17,b,w=D-83,x=L+72,z=10.6,lead=15.7,limit=3);yy+=59
sec(456,'运行记录','单卡串行执行，未修改原始 SFT 检查点')
epochs=read(K/'run/log.json')['epochs'];reload=read(K/'run/reload.json')
table(473,[129,67,79,78,87,86],['Kev 重训','更新数','训练秒数','评估秒数','总损失','峰值 GiB'],[[f"第 {z['epoch']} 轮"+('  ·  单模型入选' if z['epoch']==reload['epoch'] else ''),str(z['updates']),f"{z['train_sec']:.1f}",f"{z['eval_sec']:.1f}",f"{z['loss']:.3f}",f"{z['peak_mib']/1024:.2f}"]for z in epochs],24,[reload['epoch']])
wrap(568,f"RTX 5060 Ti 16 GB，AdamW，学习率 0.000012，批量 8，种子 1228，BF16 混合精度与梯度检查点。重载后核对 {reload['n']} 对，最大分差 {reload['max_drift']:.2g}。原 SFT 为 Qwen3-4B 第 3 轮，温度 0.7，每篇一次，上限 4,608 词元。补充集前 48 篇常规分批，后 467 篇连续批处理，随机轨迹有差异。",z=10.9,lead=16.6,limit=4)
sec(657,'复核入口')
wrap(682,'ryx925/RL-test 版本 57daf5f7，保留逐篇署名与许可。正文复核见 cross_all/review.html，名称判断见 kev_v2/review.html。两页均可离线打开。',z=11,lead=17)
wrap(731,'阈值与全部候选方法见 frozen_v2.json 和 metrics.csv。paired.csv 保存按历史来源组或泛化篇章配对重采样一万次的差值区间。多方案比较未经多重检验校正。',z=10.6,lead=16,col=muted)
finish()

c.save()
print(out)

