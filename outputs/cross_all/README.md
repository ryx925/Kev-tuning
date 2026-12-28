# 715 篇跨文体复核

[离线逐篇查看](review.html) · [分区和文体总表](scores/groups.csv) · [全指标](scores/metrics.csv) · [覆盖](scores/coverage.csv) · [逐篇](scores/per_item.csv) · [逐篇署名](input/sources/attribution_715.csv) · [来源许可](input/sources/README.md)

数据为 [RL-test 提交 57daf5f7](https://github.com/ryx925/RL-test/tree/57daf5f7a538599cdcc27616a26db58494deaf40/datasets/activity_chains_cross_genre_20261226)。依据上游清单校验。原公开测试 200 篇与 515 篇公开补充不重复，公开输入文件与公开测试的带标签文件不能重复计数。现代个人日记和社交媒体长帖各 150 篇、游记 35 篇未取得已授权的解压材料，不填入零分。保留来源和许可，仅供非商业研究使用。

## GPU 推理

原始 200 篇的预测保存在 ../sft_cross_genre/predictions.jsonl，已逐篇复现历史评分。补充 515 篇使用相同的 Qwen3-4B SFT 适配器第 3 轮、系统提示词、用户模板与采样分布。仅 text 作为样本输入。温度 0.7，top_p 1，top_k 0，最多新增 4608 个词元。Adapter 仅在内存合并。前 48 篇由 infer.py 常规分批生成，其余 467 篇用 continuous.py 连续批处理，脚本按现有 ID 断点续跑，未根据质量重采。分批策略和随机数轨迹不同。fast.log 记录了预填充和续写的 3 组数值检查，6 次首选词元均一致。补充集生成峰值约 12.54 GiB（连续批处理），之后释放显存再运行 Kev 和 NLI。见 config_public.json、continuous_public_48.json 及 pred_public.jsonl。

## 统计口径

复用 SFT 冻结快照 adjacent.compare_adjacent。overall 按事实数计算 micro-F1，分子为命中数的两倍，分母为预测和参考数之和。空分母请查 metrics.csv 的 defined 标记。空参考有效非空输出为误报，非空参考有效空输出为漏抽，格式无效另列。非空失败率 nonempty_miss_rate 同时包含漏抽和无效。文体、来源码、分区、篇幅、最大参考链和空参考均另行统计。每组按篇抽样 5000 次，种子 20261227。数据模型预标注，少部分语义复核，这些指标不能代替人工评估。

## 受限部分

确认授权并使用原资料 restore.py 在 Git 目录外恢复后，可用本目录的 prep_restored.py 接收包含 supplemental_850.jsonl 与 sources_335.csv 的目录。它校验总哈希、公开子集与分组数量后只提取 335 篇新记录。该路径因没有授权恢复文件尚未实测。随后在当地私有目录运行 prep.py restricted，用同一 WSL 环境执行 flock /tmp/ryx_kev_sft.lock python continuous.py restricted，再执行 score_all.py --require-full。本轮随附的离线浏览器仅显示公开材料，不能用于分发受限材料。严禁把私有材料、密钥或派生数据打入公开归档。

