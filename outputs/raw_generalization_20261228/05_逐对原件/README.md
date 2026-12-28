# 逐对原始记录

按活动对的 key 关联。这里直接保留早期泛化实验的八个原文件。原测试为 external.jsonl、vote_a.csv、vote_b.csv 和 ext_nli.json，公开补充为 public_pairs.jsonl、public_a.csv、public_b.csv 和 pub_nli.json。两套 no 均单独从 1 开始计数。NLI 的两个数按参考到预测、预测到参考排列，原单向比较使用第一个。

kev_next_841.csv 从上一轮 all_details.csv 仅选 external 与 public，保留 198 列、原行序和原字段值，去掉 213 对历史测试。每个活动对有两张 AI 复核票及 61 组分数、阈值与判断。另见 [逐对扩展表](../03_Kev_NLI/pairs_841.csv) 和 [方法对应表](../03_Kev_NLI/methods.csv)。