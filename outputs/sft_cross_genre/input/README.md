# 跨文体活动链与跨来源泛化测试

2026 年 12 月 26 日版共 1,050 条英文文本。全部为模型预标注，经结构校验与部分语义复核，尚未逐条人工审定。文件保持原有 ID、原始输入正文、标签与相对顺序。通用训练、验证和测试文件均保持不变。

## 评测入口

| 用途 | 文件 | 条数 |
|---|---|---:|
| 批量推理 | [generalization/inputs.jsonl](generalization/inputs.jsonl) | 200 |
| 离线评分，包含原文和参考标签 | [generalization/test.jsonl](generalization/test.jsonl) | 200 |
| 测试分层与来源 | [generalization/index.csv](generalization/index.csv) | 200 |
| 可直接读取的补充语料 | [supplemental/public_515.jsonl](supplemental/public_515.jsonl) | 515 |
| 限研究使用的补充语料 | [supplemental/restricted_335.zip](supplemental/restricted_335.zip) | 335 |

推理时使用 [system_prompt.txt](system_prompt.txt)，只将 inputs.jsonl 中的 text 提交给模型，id 用于关联。模型目标是只含 chains 的 JSON 对象。两个评测文件对应同一批 200 条，禁止同时计入样本量。不要把这 200 条及其标签用于 SFT、RL、示例选择、调参或阈值校准。原资料的 150 条篇幅配对子集与本测试有 29 条重合。不要用整份配对表做训练或验证。

人物含 person_name 和 identity_occupation。节点为 activity_name、activity_place、activity_start_time、activity_duration、sequence。先按人物与本段可证活动排序，再生成 1→2→…→N 共 N−1 条有向边。方式和出行耗时未知时填 null。同地相邻节点也连边。不能把有边数解释为真实位移次数。无合格活动时保留空数组。

## 测试集构成

| 采样组 | 文本 | 空链 | 人物链 | 活动节点 | 相邻边 |
|---|---:|---:|---:|---:|---:|
| 个人游记 | 33 | 0 | 71 | 400 | 329 |
| 事故调查报告 | 47 | 5 | 89 | 128 | 39 |
| 人物行程新闻 | 70 | 0 | 271 | 496 | 225 |
| 取消、延期或受阻 | 19 | 2 | 39 | 55 | 16 |
| 行程与活动预告 | 18 | 5 | 44 | 67 | 23 |
| 远程联系与转述 | 13 | 0 | 57 | 77 | 20 |
| 合计 | 200 | 12 | 571 | 1,223 | 652 |

本次按来源整体留出 Wikinews 120 篇、英国铁路事故调查局 32 篇、英国海事事故调查局 15 篇、Credit Card Bike Touring 18 篇与 Paul F. Uhlir 游记 15 篇。总计 69,362 词，49 篇含至少一条长达五个节点的人物链。五个来源在其余 850 条中均未出现。来源各自的题材与长度可能不同。日记、社交帖未进入这份公开测试。它衡量的是六类材料的跨来源表现，不覆盖全部文体。建议同时报告分组结果和总体结果，空链单独统计误报。

[分区摘要](manifest.json) 和 [重叠检查](overlap_check.json) 记录分区及核验范围。对仓库原有活动链、CoT、SFT 和 GRPO 输入共 20 个文件的 1,677 条不同正文进行了对比，未发现相同文本、相同 ID 或连续 12 个规范化词相同的窗口。此检查不能排除异文报道、相同真实作者或模型预训练接触。对当前 200 与 850 两侧的来源代码、非空署名、原篇标识以及正文指纹分别求交，结果均为空。

## 验证和本地恢复

在本目录运行以下命令可校验文件与公开数据，无需安装第三方包。

~~~bash
python restore.py
~~~

授权研究者可在仓库之外指定一个尚不存在的输出目录，按提示输入另行保存的密码。也可用 --key-file 传入本地密码文件路径。密码和解压后的文件不要提交到公开仓库。

~~~bash
python -m pip install pyzipper==0.4.0
python restore.py --out ~/activity_chains_research_850
~~~

恢复后 supplemental_850.jsonl 由 515 条公开补充文本和 335 条受限补充文本组成。all_1050.jsonl 同时包含测试和补充数据，仅用于存档核对。两份文件均核验 SHA-256。公开材料的逐条署名、来源链接和适用条件见 [来源说明](sources/README.md) 及 [逐条索引](sources/attribution_715.csv)。使用时请保留来源和相应许可。
