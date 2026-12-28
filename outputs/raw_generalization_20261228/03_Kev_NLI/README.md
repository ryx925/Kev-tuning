# Kev 与 NLI 异名活动判定

[逐对全表](pairs_841.csv) 覆盖 715 篇公开文本中有异名对的 350 篇，共 841 对。external 是原留出 200 篇中的 169 对，public 是公开补充 515 篇中的 672 对。仅保留这两区及汇总表的 all_cross 合计，排除历史测试 213 对及训练、验证样本。分区汇总的合计行不能与两个分区再相加。

## 如何定位一对活动

- key 是唯一键，no 只在分区内唯一。id 关联上游篇目，book 是文体，source 是来源。预测名称 p 位于预测 chains[pi].nodes[i]，参考名称 g 位于参考 chains[gi].nodes[j]，下标从 0 开始。actor 为参考人物，pred_actor 为预测人物。仅收录上游已对齐且归一化名称不同的活动。
- a、b 是两次独立 AI 投票。vote 中 Y 为接受，N 为拒绝，X 为上游错配，D 为分歧，U 为存疑。Y 342 对和 N 220 对来自 286 篇，用于计算接受类 F1。另有 X 223 对、D 53 对、U 3 对。external 的 169 对有 reason_a、reason_b，public 原票表没有理由列，672 对均留空。
- [当前请求](requests_841.jsonl) 按原行保留 kev_next/test_inputs.jsonl 中的 841 个请求。与 kev_solo 及 kev_v2 对应输入一致。[早期请求](requests_kev1_841.jsonl) 来自 kev_v2/pilot_ext.jsonl 与 public_old.jsonl。两版上下文最多各 196、115 词。cli/ 保留 kev_next 四组公开输出，每组 841 行。正文片段沿用本包逐篇署名与授权条件，仅供本地非商业研究。

## 列与原始文件

逐对表前 198 列按原顺序保留 outputs/kev_next/all_details.csv 的公开行。追加 kev_v2/external.jsonl、public_pairs.jsonl 的坐标及上游人物信息，合并 kev_solo/head/all_scores.csv、kev_v2/details.csv、sensitivity_rows.csv。同名列逐值一致后只留一列。两份原票来自 kev_v2/vote_a.csv、vote_b.csv 或 public_a.csv、public_b.csv。

[方法索引](methods.csv) 按实验和档位列出分数、阈值与判定所在列，不同实验可共用对照列。score ≥ threshold 时 accept 为 1。保留原始数值字符串，请用文本方式读取 CSV，尤其不要截短校准阈值。nli_ab、nli_ba 和 qwen_ab、qwen_ba 分别按参考到预测、预测到参考的顺序记录双向分数。Qwen 与融合列属于早期对照。

- 主实验 main 无后缀，mid 和 tight 各有同名后缀。repeat_E2、repeat_E3_10、E8_repeat 是换种子复验。E8 与 E8_repeat 默认采用 midpoint，和主实验 mid 分开。E0_cal 与 E3_10_cal 为补充校准。
- 原表缺少的 13 组逐对列按原始分数和锁定规则补齐，见方法索引 value_origin。它们包括 E8 两种子的 ordinary、三个 E8 对照的 midpoint 和 kev_v2 的八组 strict。阈值取自对应 locked.json、calibration/cut.json 或 frozen_v2.json，沿用原评分公式，未重新定阈。
- tables/ 保留 outputs/ 下对应实验的原始字段和行序。metrics 为分区，groups 为分文体或来源，paired 为配对比较。中文表为原显示精度，精确值以英文表为准。部分原表附有选点时的验证统计量。空白指标表示原表未定义。

## 检查与回放

已逐键核对双票、名称、坐标、两版请求、原模型分数、阈值及判定，并按分区和文体复算混淆计数及指标。未重新运行模型。配对差值已核对，置信区间沿用原表。

replay_诊断性计分/ 仅收录 kev_next 的 715 篇固定抽取结果回放。cross_replay_rows.csv 的 adds 以 | 分隔逐对 key，cross_replay.csv 为汇总。name_only 仅补名称，name_instance 同步重算相邻边和属性。reference_Y 及 confirmed 使用事后票，只供诊断。回放中的零分母按原程序记 0。
