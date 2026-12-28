from methods import *
from zipfile import ZipFile,ZIP_DEFLATED
dst=here/'对照结果';dst.mkdir(exist_ok=True)
def tab(f):
 with (here/f).open(encoding='utf-8-sig')as csvf:return list(csv.DictReader(csvf))
def pct(z):return f'{float(z)*100:.2f}'
def md(head,rr):
 row=lambda v:'| '+' | '.join(map(str,v))+' |'
 return '\n'.join([row(head),row(['---']+['---:']*(len(head)-1))]+[row(r)for r in rr])
R=read(here/'results.json')
A={l:set(v)for l,v in read(here/'accepted.json').items()}
frozen=read(here/'frozen.json')
F={z['label']:z for z in frozen['rows']}
def part(s):return {z['label']:z for z in R if z['source']==s}
D=part('real');B={(z['label'],z['metric']):z for z in tab('bootstrap.csv')}
names={'strict':'原始严格评分','original':'DeBERTa-base 互推','g2p68':'Base 金标推出预测','base':'Base 提高互推阈值','small97':'DeBERTa-small 互推','distil90':'DistilRoBERTa 互推','framed':'Base 加入人物','vote':'三款 NLI 多数通过','lexical':'字词相似度','qwen50':'Qwen 判断活动短语','context50':'Qwen 结合原文','guard_mix_q':'Qwen 短语与冲突过滤','guard_mix_all':'完整融合与冲突过滤','mix_context_balanced':'Qwen 两种输入，优先配对 F1','guard_mix_context_balanced':'Qwen 两种输入与冲突过滤','reference':'全采纳本次多数同义对'}
focus=['original','base','distil90','guard_mix_q','guard_mix_all','mix_context_balanced']
assert frozen['selected']['precision']['label']=='guard_mix_all' and frozen['selected']['balanced']['label']=='mix_context_balanced'
assert D['reference']['positive']==277
for name in ['one','two']:
 assert not (here/f'blind/fields_{name}.txt').read_text(encoding='utf-8-sig').splitlines()[0].strip()
assert len(tab('attribute_changes.csv'))==122
rr=[]
for k,n in names.items():
 m=D[k]
 assert m['tp']+m['fp']==m['accepted']
 if k in ('strict','reference'):continue
 h=F[k]
 rr.append([n,h['t'],f"{h['tp']}/{h['accepted']}",m['tp'],m['fp'],*[pct(m[q])for q in ('precision','recall','f1')]])
lines=['# 4B SFT 活动同义判定对照','2026 年 12 月 23 日　·　2173ed7　·　Qwen3-4B 加权 SFT 第 3 轮　·　固定原始输出',
'## 先看真实文本的误奖风险',
'原有 DeBERTa-base 双向 0.68 在 209 篇真实测试文本中补对 44 对、错给 8 对。提高到验证集选定的 0.93 后，补对 35 对、错给 2 对。实际少了 6 对误奖，代价是少找回 9 对同义表达。',
'不用 NLI 的 Qwen 短语方案在测试集找回 75 对、误奖 9 对。它先交换两侧顺序，用冻结的 4B 基座做两次简短判别，再结合字词重合、时地和冲突信号。建议优先用来筛查漏判。完整融合找回 106 对、误奖 16 对，适合扩大复核范围。两者在测试集的精确率都未到 90%。',
'**建议用于下一轮奖励试验**　保留字面命中，对未命中名称采用 Base 双向均达到 0.93 的保守规则。对身份方向、请求与结果、复合动作等争议类型保留检查。出行边仍要求人物、相邻端点与方向全部一致。若自动奖励必须尽量少错，先把语义新增的边单独记录，避免直接在多项字段上叠加奖励。',
'## 一　哪些方法能识别同义活动',
'真实测试集包含 4,510 个待判定的非字面活动配对。三份独立模型盲审中至少两票同意的有 277 对。表中精确率按补对数除以新增接受数，召回率按补对数除以 277。验证列是验证集的补对数 / 新增接受数。各率为百分数。',
md(['方案','阈值','验证','测试补对','误奖','精确率','召回率','配对 F1'],rr),
'DeBERTa-small 的 0.97、DistilRoBERTa 的 0.90 和 Base 的 0.68 沿用早期实验作对照。DistilRoBERTa 在新验证集只接受 20 对，低于预设的 30 对门槛。0.77 和 0.71 分别是两个融合评分器的判定阈值，不能当作 NLI 蕴含概率。不同模型的分值不可直接横比。',
'## 二　回到完整抽取任务',
'自动 F1 把本方法通过的名称全部替换后，用原评分器重算。复核后 F1 仅保留其中获盲审多数票的名称，重新评分。两列都包含原已命中的字段。复核不会再把漏掉的其他同义对补回，也不会删除原预测。最后一行单独展示采纳全部 277 对的结果。',
md(['方案','整体严格或自动 F1','整体复核后 F1','活动名复核后 F1','边自动命中','边复核后命中','边复核后 F1'],[[names[l],*[pct(D[l][x]) for x in ['auto_overall','verified_overall','verified_activity_name']],D[l]['auto_edge_only_tp'],D[l]['verified_edge_only_tp'],pct(D[l]['verified_edge_only'])] for l in ['strict']+focus+['reference']]),
'完整融合的 62 条边命中在剔除活动误配后剩 56 条，原严格命中为 29 条。高召回的 Qwen 双输入方案则由 129 条降到 86 条。直接以自动评分升幅选择奖励模型，会倾向于宽松判定。',
'## 三　单独处理属性写法',
'在原本已对齐的人物、字面活动名和方向正确的相邻边上，只处理两侧均非空的字段。统一弯引号与直引号，按字段处理冠词和 at、on、for 等前置词，出行方式采用短词表。未删掉地名、具体日期、数量等信息。两份额外模型盲审均接受本批 122 项替换，其中 9 项来自真实文本、113 项来自生成文本。这项附加检查参照过本批写法，属于探索性结果，需要新样本验证。',
md(['来源','严格 F1','只归一化属性 F1','变化（百分点）'],[[n,pct(d['before']['f1']),pct(d['after']['f1']),f"{100*(d['after']['f1']-d['before']['f1']):+.2f}"]for n,d in zip(['真实 209 篇','生成 52 篇','全部 261 篇'],read(here/'attribute_results.json').values())]),
'例如 “Lupin’s rooms” 和 “Lupin\'s rooms” 只差撇号。属性规则对生成文本收益明显。真实文本里的难点更集中在判断谁做了什么、两侧是否保留了相同动作与结果。附表 combined_fields.csv 另列出属性规则与各项活动方法一起启用后的重算值。',
'## 四　典型样本',
md(['样本','预测','金标','复核判断'],[
 ['benjamin_franklin_ch06_004','read plays to her in the evenings','read plays to her','接受，晚间可由时间字段单列'],
 ['benjamin_franklin_ch18_002','Translate Franklin papers into French','translate them into French','接受，原文能明确 them 的指代'],
 ['benjamin_franklin_ch01_006','Consulted visitors on local and church matters','Advised visitors on town and church affairs','拒绝，征求意见与提供建议方向相反。Base 0.93 仍误判'],
 ['benjamin_franklin_ch02_004','Read Xenophon’s Memorable Things of Socrates','procur’d Xenophon’s Memorable Things of Socrates','拒绝，取得书与阅读是两个动作'],
 ['ch15_014','check their oak grove again','check their oak grove again, find it secure','拒绝，金标还确认了安全。完整融合为两个人物各错给一次，额外带来两条边命中']]),
'## 五　结果有多稳',
'下表给出 10,000 次按篇配对重采样的 95% 区间。最后两列保留真实测试集、去除与验证集共有作品编号 IT 后重算，阈值不变。这不是完全按作品重新训练的试验。',
md(['方案','精确率区间','召回率区间','去 IT 精确率','去 IT 召回率'],[[names[k]]+[f"{pct(B[k,m]['low'])}–{pct(B[k,m]['high'])}"for m in ['precision','recall']]+[pct(part('real_noIT')[k][m])for m in ['precision','recall']]for k in focus]),
'真实测试文本中 126 篇来自富兰克林自传。按篇区间没有覆盖作品间分布变化、标注标准和共用模型的偏差。参考集是三次独立模型审阅的多数意见，允许明确同指、忠实改写、时间地点独立表达。模型审阅者可能共享错误，且没有人工裁决。原有字面命中未作反向审查。',
'### 与上次严格双复审核对',
'本次全量盲审允许忠实概括，上次先由语境模型提名、再由两个复审者都接受。对以下方法新接受的配对，只核对和上次复审重叠的子集。上次未审过的配对不能算错。两次判断的差异也反映了概括到什么程度仍算同义这一不确定性。',
md(['方案','新接受','本次三票全同意','上次有记录','上次两人同意'],[[names[k],*[D[k][z]for z in ['accepted','vote3','prior_reviewed','prior_approved']]]for k in focus]),
'本次只评估严格规则已配对的人物下的活动名称。先前人物别名和所有属性一起放宽后得到的 27.18% 属于另一种判定范围，不宜直接作为本表的上限。',
'## 六　实验方法及复现',
'1. 核验验证集 249 篇、测试集 261 篇的原始输出、金标和严格评分。其中真实文本分别为 203 和 209 篇。预测内容不做修复。人物固定为现有相邻边评分器的匹配结果。字面命中先锁定，余下的节点在同一人物内逐对比较。两侧跨验证与测试的活动名有序对交集为空。',
'2. 954 组人物链、9,084 个候选配对。三位模型审阅者分别看到匿名活动列表，可查原文，左右随机交换。独立给出一对一匹配。候选先按方法阈值筛选，再最大化配对数、同数时最大化得分。不修改原始输出，未配对的多抽、漏抽仍按原规则处理。',
'3. 三种本地 NLI 分别为 MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli、cross-encoder/nli-deberta-v3-small 和 cross-encoder/nli-distilroberta-base。默认看活动短语，另设加入人物的 Base 输入。金标推出预测只看单向，互推取两个方向最小值。Base 旧阈值下测试集逐对判定与之前相同。',
'4. Qwen3-4B 使用不带 SFT 适配器的冻结基座。比较仅给人物和两个短语、另给整篇原文两种输入。互换顺序后取两次 Yes 相对 No 的较低分。它与抽取器共享基座，可能偏好同一类表达。单独一轮离线批量打分耗时约 179 秒，加原文约 414 秒。没有将第二份 4B 加载到 GRPO 训练进程。',
'5. Qwen 短语与冲突过滤使用短语分数、字词顺序、长度、字符三元组、时地相符等特征。完整融合增加原文判别和三款 NLI 分数。使用 L2 正则逻辑回归进行校准，仅用真实验证集。按作品留一得到验证分数，再用全部真实验证样本拟合测试时采用的系数。冲突过滤要求双方互为最佳，竞争配对分差至少 0.08，并对否定、重复、计划、并列动作、陈述与行动、相反方向及数字不一致等情况放弃判定。',
'6. 先按验证集新增接受至少 30 对、精确率至少 90% 筛选，再按补对数优先选阈值，未过线的对照保留为诊断。另有一套以验证集配对 F1 优先的阈值。按此规则，完整融合在验证集为 74/82，双输入 Qwen 高召回方案为 185/308。所有阈值与方法选定后才统一计算测试指标。方法设计参考过验证错例。测试集已在以往实验中使用，本轮是固定输出的回顾性分析。',
'7. 逐对表中 positive_votes 为本轮同义票数，prior_votes 为先前双复审通过票数，−1 表示上次未审。各方案 1 表示它实际配对，0 表示没有。auto 是自动得分，verified 表示删除与本轮复核不符的新同义替换后重算。所有 CSV 比率使用 0 到 1。模型代号和阈值见「方案索引.csv」。']

import shutil
extra={'oneway':'Base 单向','small':'DeBERTa-small 双向','distil':'DistilRoBERTa 双向','qwen':'Qwen 短语双序','context':'Qwen 全文双序','both_q':'Qwen 两种输入均同意','cheap':'Base 两种输入加文字特征','mix_nli':'三款 NLI 与文字特征','mix_q':'Qwen 短语与文字特征','mix_both':'Qwen 短语与 Base 两种输入','mix_context':'Qwen 两种输入与文字特征','mix_all':'完整融合','agree':'Qwen 通过后使用 Base 两种输入均值'}
def title(k):
 if k in names:return names[k]
 if k in extra:return extra[k]
 if k.endswith('_balanced'):return title(k[:-9])+'，优先配对 F1'
 if k.startswith('guard_'):return title(k[6:])+'，冲突过滤'
 raise KeyError(k)
csvout(dst/'方案索引.csv',[dict(代码=l,方法=title(l),阈值=z['t'],验证补对=z['tp'],验证误奖=z['fp'],验证通过门槛=z['eligible'],真实测试补对=D[l]['tp'],真实测试误奖=D[l]['fp'],真实测试精确率=D[l]['precision'],真实测试召回率=D[l]['recall'],真实测试配对F1=D[l]['f1']) for l,z in F.items()])
examples=[];audit=[]
for v in tab('test_pairs.csv'):
 if v['source']!='real':continue
 i=int(v['pair'])
 if not Y[i]and not any(i in A[l] for l in focus):continue
 row=dict(编号=i,样本=v['id'],人物=v['actor'],预测=v['prediction'],金标=v['gold'],同义票数=v['positive_votes'],历史严格复核票数=v['prior_votes'])
 for l in focus:row[names[l]]=('补对' if Y[i]else '误奖') if i in A[l] else ('漏判' if Y[i]else '未匹配')
 audit.append(row)
 if not Y[i]and any(i in A[l]for l in ['base','original','guard_mix_q','guard_mix_all']):examples.append(row)
csvout(dst/'重点方案错例.csv',examples)
csvout(dst/'真实文本判定对照.csv',audit)
for src in ['results.csv','by_metric.csv','by_passage.csv','test_pairs.csv','frozen.csv','bootstrap.csv','combined_fields.csv','attribute_changes.csv','calibration.csv']:
 shutil.copyfile(here/src,dst/src)
lines.insert(2,'[查看主要方案的误奖实例](重点方案错例.csv)　·　[真实文本配对对照](真实文本判定对照.csv)　·　[全部阈值与方法](方案索引.csv)　·　[整体和分项得分](results.csv)')
(dst/'同义判定对照.md').write_text('\n\n'.join(lines)+'\n',encoding='utf8')
pack=here/'SFT_2173ed7_同义判定对照.zip'
with ZipFile(pack,'w',compression=ZIP_DEFLATED,compresslevel=8) as z:
 for p in sorted(dst.glob('*')):z.write(p,p.name)
with ZipFile(pack)as z:
 assert z.testzip()is None
 for p in dst.glob('*'):assert z.read(p.name)==p.read_bytes()
for method in focus:
 assert sum(row[names[method]]=='补对' for row in audit)==D[method]['tp']
 assert sum(row[names[method]]=='误奖' for row in audit)==D[method]['fp']
print(len(lines),len(examples),len(audit),pack.stat().st_size)

