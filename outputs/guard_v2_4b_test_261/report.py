from pathlib import Path
import os,csv,html,json,zipfile,hashlib
from collections import Counter
here=Path(__file__).resolve().parent
os.chdir(here)
def rows(name):
 with open(name+'.csv',encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def pct(s):return f'{float(s):.2%}'if s!=''else '—'
def f(r,c='f1'):return pct(r[c])
def dif(a,b):return f"{(float(a['f1'])-float(b['f1']))*100:+.2f}"
stats={(r['scope'],r['method'],r['variant'],r['metric']):r for r in rows('all_metrics')}
c={(r['scope'],r['method']):r for r in rows('acceptance')}
def st(n='guard_v2',scope='all',field='overall',style='name_instance'):
 return stats[scope,n,'strict'if n=='baseline'else style,field]
def table(head,rs,highlight=()):
 return '<div class="table"><table><thead><tr>'+''.join('<th>'+h+'</th>' for h in head)+'</tr></thead><tbody>'+''.join('<tr'+(' class="hl"'if i in highlight else '')+'>'+''.join('<td>'+html.escape(str(v))+'</td>'for v in r)+'</tr>'for i,r in enumerate(rs))+'</tbody></table></div>'
scope=list(dict.fromkeys(g for g,m in c))
met={'overall':'整体','person':'人物','activity':'活动','activity_name':'活动名称','edge_only':'有向相邻边','travel':'出行','travel_info':'出行属性','travel_mode':'出行方式','travel_duration':'出行时长','time':'时间','content':'内容'}
def summary(g):
 a,b,z=[st(m,g)for m in ['baseline','nli','guard_v2']]
 n,q=c[g,'nli'],c[g,'guard_v2']
 return [q['label'],q['docs'],q['yn'],f(n),f(q),f(a),f(b),f(z),dif(z,b)]
def task(k):
 a,b,z,y=[st(m,'all',k)for m in ['baseline','nli','guard_v2','guard_v2_confirmed']]
 return [met[k],f(a),f(b),f(z),dif(z,a),z['added'],f(y)]
def chain(n,m,style):
 a=st(m,style=style)
 return [n,a['tp'],a['added'],f(a,'precision'),f(a,'recall'),f(a),f"{float(a['delta_pp']):+.2f}"]
scopes=table(['分区或文体','篇数','共识对','NLI 接受 F1','联合接受 F1','严格整体 F1','NLI 整体 F1','联合整体 F1','联合较 NLI / 点'],[summary(g)for g in scope],[0,1,2])
parts=table(['事实类型','严格 F1','NLI F1','联合 F1','较严格 / 点','增计命中','双票确认 F1'],[task(k)for k in met],[0])
chain_table=table(['计分方式','命中','增计','精确率','召回率','整体 F1','较严格 / 点'],[chain(*z)for z in [('严格匹配','baseline','strict'),('NLI 仅名称','nli','name_only'),('联合仅名称','guard_v2','name_only'),('NLI 名称、边与属性','nli','name_instance'),('仅 Kev 名称、边与属性','kev_v2','name_instance'),('联合名称、边与属性','guard_v2','name_instance'),('NLI 双票确认后联动','nli_confirmed','name_instance'),('仅 Kev 双票确认后联动','kev_v2_confirmed','name_instance'),('联合双票确认后联动','guard_v2_confirmed','name_instance')]], [5])
classes=[]
for m,label in [('nli','单向 NLI'),('kev_v2','单独使用 Kev'),('guard_v2','Kev 与双向 Qwen')]:
 v=c['all',m]
 classes.append([label,v['tp'],v['fp'],v['fn'],v['tn'],f(v,'precision'),f(v,'recall'),f(v,'fpr'),f(v)])
ac=table(['方法','正确接受','误收','误拒','正确拒绝','精确率','召回率','误收率','接受 F1'],classes,[2])
detail=[]
for r in rows('pairs_213'):
 if r['guard_v2_accept']=='1' or r['nli_accept']=='1':
  detail.append([r['id'],r['actor'],r['g'],r['p'],r['vote'],'通过' if r['nli_accept']=='1'else '拒绝','通过'if r['guard_v2_accept']=='1'else '拒绝'])
detail.sort(key=lambda x:(x[4]=='Y',x[-1]==x[-2],x[0]))
cases=table(['样本','人物','参考活动','4B 输出','复核','NLI','联合'],detail)
page="""<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Qwen3-4B 原测试集语义复核</title><style>
*{box-sizing:border-box} body{margin:0;background:#f3f6f7;color:#172e46;font:15px/1.65 "Segoe UI","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}main{max-width:1170px;margin:auto;padding:30px 22px}header{background:#15334a;padding:26px 30px;border-radius:12px;color:white}h1{margin:6px 0;font-size:26px}header span{font-size:13px;color:#a9d9d9}header p{margin-bottom:0}section{background:white;padding:21px 24px;border:1px solid #dce6e9;border-radius:10px;margin-top:16px}h2{font-size:19px;margin:0 0 10px}p{margin:10px 0 0}small,footer{display:block;font-size:13px;color:#536b7c;margin-top:14px}.table{overflow:auto}table{border-collapse:collapse;width:100%;white-space:nowrap;font-size:14px}td,th{text-align:right;padding:8px 11px;border-bottom:1px solid #e4ecee}th{background:#eef3f6;color:#385873;font-size:13px}td:first-child,th:first-child{text-align:left}.hl{color:#00695d;background:#e9f7f4;font-weight:600}details td{white-space:normal;text-align:left;vertical-align:top}details td:nth-child(3),details td:nth-child(4){min-width:220px}details td:first-child{max-width:200px;overflow-wrap:anywhere}summary{color:#09675c;cursor:pointer;font-weight:600;margin-bottom:8px}.tip{border-left:3px solid #bb7726;background:#fcf4e7;padding:8px 13px;color:#68401a}@media(max-width:680px){main{padding:10px}header,section{padding:14px}h1{font-size:21px}}@media print{body{background:white}main{padding:0}section{break-inside:avoid}table{font-size:10px}td,th{padding:5px}header{color:#173248}header span{color:#345}}</style>
<main><header><span>Qwen3-4B 加权 SFT　第 3 轮　/　原测试集　/　2026-12-28</span>
<h1>相比 NLI，活动名称接受 F1 提高 17.47 个百分点</h1>
<p>同一批 261 篇预测按 NLI 和联合规则重计，整体 micro-F1 分别为 33.01% 和 33.30%。原严格成绩为 32.58%。</p></header>
<section><h2>01　改写判定</h2>"""+ac+"""
<p>95 篇包含 213 对异名活动。两次 AI 复核一致认定 86 对可接受、35 对不可接受。其余 76 对明显错配、15 对分歧、1 对存疑，均不进入上表。</p>
<p>联合规则较 NLI 多正确接受 13 对，少误收 2 对。按 16 个来源组配对重抽 10,000 次，接受 F1 差值的 95% 区间为 +0.97 至 +32.22 个百分点。在 121 对共识样本中，联合规则比单独用 Kev 少误收 3 对，也少识别了 3 对正确改写。单独用 Kev 在全部 213 对中放行了 46 对，其中 39 对获双票认可、4 对被双票否决、1 对明显错配、2 对尚无定论。</p></section>
<section><h2>02　整链回放</h2>"""+chain_table+"""
<p>预测和参考的事实数始终为 7,632 和 8,715。联合判定在全部候选中放行 38 对，包括 36 对双票认可、1 对误收、1 对分歧。联动计分另增 13 条有向相邻边、5 项出行方式和 3 项出行时长。共 31 篇增加了 59 项命中，230 篇未变。只统计双票认可的通过项时，联动增计 57 项。</p>
<p class="tip">自动重计分包含可能错误的放行。双票确认依赖事后标签。原模型没有重新生成，严格分数保持不变。整体 F1 较 NLI 高 0.29 个百分点，按 64 个来源组配对重抽的 95% 区间为 −0.13 至 +0.97，尚不能确认稳定提升。</p></section>
<section><h2>03　按测试来源和文体</h2>"""+scopes+"""
<small>前 3 行是总计和两个来源小计。真实文本与生成文本分别沿用原索引中的文体和类别。横线表示没有可用分母。真实小说的接受 F1 从 50.00% 降到 44.44%。社会史只有 8 对共识且没有负例，生成子类样本也很少。</small></section>
<section><h2>04　联动计分的各项 F1</h2>"""+parts+"""
<small>各项差值均按未取整分数计算。整体计分汇总人物、活动、出行和时间。同一人物、同一方向的两端节点匹配后才重算边与出行方式、时长。双票确认列使用联合规则并限于双票认可的候选。部分指标包含相同事实，增计命中数不能跨行相加。</small></section>
<section><details><summary>查看任一方法放行的候选及复核标签</summary>
<p>Y 为认可，N 为拒绝，D 为分歧。X 表示上游错配，U 表示存疑。完整的 213 对分数与标签见同目录 pairs_213.csv。</p>"""+cases+"""</details></section>
<footer>使用 Qwen3-4B SFT 第 3 轮原始输出，温度 0.7，249 篇格式有效，12 篇格式无效仍纳入统计。Kev LoRA 第 1 轮分差至少 1.4375，并且未加载 SFT 适配器的冻结 Qwen3-4B 在两个方向上的 Yes 概率均至少 0.5 才接受。单向 NLI 阈值为 0.8625534176826477。全部阈值沿用验证设定。测试集此前已分析，AI 复核可能存在共同偏差。</footer></main></html>"""
(here/'4B测试指标总结.html').write_text(page,encoding='utf8')
(here/'说明.txt').write_text("""Qwen3-4B SFT 第 3 轮，原测试集 261 篇
可直接用浏览器打开 4B测试指标总结.html，无需联网。
all_metrics.csv 提供按来源和文体拆分的各项 TP、预测数、参考数、精确率、召回率和 F1。比率为 0 到 1 的小数，delta_pp 为较严格基线增加的百分点。
acceptance.csv 记录名称判定统计。acceptance_paired.csv 和 overall_paired.csv 提供分组配对抽样的差值区间。
pairs_213.csv 中 g 是参考名称，p 是模型名称，a 与 b 是两次 AI 复核。Y 为通过，N 为拒绝，X 为上游错配，D 为意见分歧，U 为存疑。只有合并结果 vote 为 Y 或 N 的候选用于接受 F1。
decisions.json 是各方法放行的候选键。replay_rows.csv 是按篇的计分结果，replay.csv 汇总来源。name_only 仅重计活动名称，name_instance 同时重计相关边和出行属性，confirmed 只保留经过双票认可的放行项。
audit.json 记录源文件校验信息。report.py 可在解压目录中使用 Python 3.10 以上版本重新生成 HTML 与压缩包。
recompute.py 复算全部指标，需在原项目 outputs/guard_v2_4b_test_261 下使用 RL-test/.venv 的 Python 运行。依赖本机原项目、原预测和已有打分，压缩包未附模型或原项目。无需重新推理。
""",encoding='utf-8-sig')
files=[p for p in here.iterdir()if p.suffix in ('.py','.json','.csv','.html','.txt')]
dest=here.parent/'4B测试集联合判定指标与明细.zip'
with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED)as z:
 for p in files:z.write(p,p.name)
with zipfile.ZipFile(dest)as z:
 assert z.testzip()is None
 for p in files:assert p.read_bytes()==z.read(p.name)
print('verified',len(files),dest.stat().st_size,len(detail))
for field in met:print(task(field))
for group in scope:print(summary(group))
