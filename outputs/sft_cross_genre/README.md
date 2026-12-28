# Qwen3-4B SFT 跨来源泛化测试

[双击逐篇复核](review.html) · [分组总表](scores/groups.csv) · [指标分子分母](scores/metrics.csv) · [原始预测](predictions.jsonl) · [审计](scores/audit.json)

## 口径

使用 [ryx925/RL-test 提交 57daf5f7](https://github.com/ryx925/RL-test/tree/57daf5f7a538599cdcc27616a26db58494deaf40/datasets/activity_chains_cross_genre_20261226) 的 generalization 测试部分。input 仅为评测所需文件、说明、摘要和署名。没有解包受限补充材料。按上游 SHA256SUMS 核对评测文件，Windows 换行已恢复为上游 LF。保留 [来源与许可](input/sources/README.md) 以及 [逐篇索引](input/sources/attribution_715.csv)。参考标签由模型预标注，仅部分复核，不能视为独立人工金标。

使用 WSL 的 sft/run_refined_4b_B_2173ed7/checkpoint-epoch-3。第 3 轮由原监督微调验证集选出，adapter SHA256 为 97efe1800afac25bc3a25f5f25cf17b52af64930cbce71acbe2a9d17bca8f3ea。只在内存合并 LoRA，以 BF16 运行。推理脚本只读取 inputs.jsonl 中的正文作为样本输入，ID 只作关联。沿用 SFT 用户模板并采用新数据集指定的系统提示词，关闭思考模式。未使用 Kev、补充语料或新测试标签做训练、选择与校准。

[推理配置](inference_config.json) 记录模型、输入、顺序和随机性。按提示长度递增分批，左填充，批量上限 16，随机种子 42 加该批起始序号。温度 0.7、top_p 1、top_k 0、无重复惩罚，最多新增 4,608 词元。按行遇 EOS 停止并压缩缓存。一次抽样，原评测逐条种子与本次批量抽样的随机轨迹不同。未调生成参数或重采表现差的样本。按批合计约 1,079 秒生成 71,035 个词元，峰值 PyTorch 显存约 12.68 GiB。infer.log 与 resume.log 分别覆盖前 128 条及后 72 条。两次运行之间显卡交给了 Kev 实验。

采用冻结快照的 adjacent.compare_adjacent，允许原有别名规则。先对齐人物，再严格比较名称、属性、时间和同一人物的有向相邻边。整体 micro-F1 为 2 × 869 / (4,075 + 4,633)。人物字段 F1 同时覆盖名字和身份职业。无效输出计作无预测事实，和有效空链分开统计。全篇重采样 5,000 次，按组分别计算 95% 百分位区间，不覆盖来源变化、标注误差或模型多次采样变化。来源与文体部分重合，不能单独归因。

## 关键结果

- 整体 19.96%，名称 14.69%，相邻边 3.56%。194 篇输出有效，4 篇 JSON 解析错误、2 篇结构错误。没有输出达到生成上限。7 个完全匹配均为空链。
- 188 篇参考非空，45 篇预测有效空链，6 篇无效。12 篇参考为空，5 篇误报。复核 X0003 和 X0102 可以看到同一文体中相反的时态错误。
- [逐边诊断](scores/edge_diagnosis.csv) 按参考边分解 652 条。无效或空链影响 72 条，人物未对应 36 条，该人物两端名称均未出现 333 条，仅有一端 184 条，两端齐但无可用同向边 5 条，严格命中 22 条。按名称多重集检查，未进行额外的语义判定。重复名称按顺序消耗命中数，具体重复实例不一定唯一。
- [逐篇指标](scores/per_item.csv) 与 [原始评分对象](scores/scores.jsonl) 保留全部 200 个 ID。groups.csv 的 short、long 以 311.5 个英文词为界，每组 100 篇。5plus 表示至少一条参考人物链包含 5 个或更多节点。空参考与预测均无某字段时分母可为零，以 metrics.csv 内的 defined 标志为准。

## 当前机器复现

在 RYX 根目录用 PowerShell 重算评分并构建本地复核页，无需 GPU。默认沿用本机 WSL 的原 SFT 运行快照。

~~~powershell
.\RL-test\.venv\Scripts\python.exe -B -X utf8 outputs/sft_cross_genre/score.py
.\RL-test\.venv\Scripts\python.exe -B -X utf8 outputs/sft_cross_genre/edges.py
.\RL-test\.venv\Scripts\python.exe -B -X utf8 outputs/sft_cross_genre/make_view.py
~~~

若要重新推理，请复制这套输出到独立目录，只保留输入和代码，避免读取本轮 predictions.jsonl 触发断点跳过。WSL 进入该目录后，执行下列命令。无需修改上游训练目录。

~~~bash
source ~/.venvs/sftrl/bin/activate
HF_HUB_OFFLINE=1 PYTORCH_ALLOC_CONF=expandable_segments:True flock /tmp/ryx_kev_sft.lock python -B -u infer.py
~~~
