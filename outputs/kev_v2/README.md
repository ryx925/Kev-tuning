# 第二次 Kev 试验与 SFT 公开分区复测

先看 [分文体与分区对照](../分文体与分区对照.csv)、[逐对复核](review.html)、[逐篇复核](../cross_all/review.html)。两个 HTML 均可独立离线打开。原文转载与改编的署名及授权说明见 [来源](../cross_all/input/sources/README.md) 和 [逐篇署名](../cross_all/input/sources/attribution_715.csv)，仅供本地非商业研究。未上传或改写原仓库。

## 本轮结果

- 现有 Qwen3-4B SFT 第 3 轮在 715 篇公开文本上的严格整体 micro-F1 为 20.25%。原留出 200 篇为 19.96%，公开补充 515 篇为 20.34%。另 335 篇加密，日记和社交帖没有有效观测，游记只覆盖 215/250。参考为模型预标注，只有部分语义复核。
- 350 篇出现了 841 对已配对的异名活动。286 篇提供了 562 对 Y/N 共识样本，另有 223 对上游错配 X、53 对分歧 D、3 对存疑 U。两次独立 AI 盲审可能有共同偏差。历史 261 篇另有 213 对，121 对获 Y/N 共识，曾被分析，只做诊断。
- 接受类 F1 为 2TP/(2TP+FP+FN)。单向 NLI 为 37.33%，重训 Kev 单独判为 63.96%，但误收率 27.27%。重训 Kev 和双向 Qwen 均通过为 61.33%（+24.01 个百分点，按篇配对 95% 区间 +17.57 至 +30.57），误收率 10.00%，NLI 为 5.00%。在补充分区前者为 10.80%，超过 10% 的目标。严格联合为 50.00%（+12.67，区间 +5.76 至 +19.64），误收率为 5.45%。预告类的接受 F1 皆为零，未实现各文体都提升。
- 见 [方案](plan.json)、[扩展方案](extension_plan.json) 和 [验证决策](frozen_v2.json)。最先考虑的加权方案 fusion 在泛化合计中 F1 为 75.81%，误收率 27.73%，未达目标。常规重训联合方案是预先加入的补充对照。严格联合及同时要求两套 Kev 通过的分析在主结果出来后补做，使用既有验证阈值。所有方案共用样本，区间未为多重比较校正。没有按泛化或历史测试票拟合模型与阈值。真实标签无保证，结果不保证能迁移到其他文体。
- 历史数据使用 activity_chains_refined_20261217，保持和原 SFT 预测一致。训练标签为构造样本。没有更改 SFT、实施 GRPO 或切换线上评分。常规联合每个样本另需两次 Qwen3-4B 方向判断。实际分模型跑全量并缓存，未测在线延迟。

## 判定方法与文件

- [训练来源](v2_sources.jsonl)、[数据审计](data_audit.json)、[训练日志](run/log.json)、[验证表](validation.csv)、[冻结指纹](freeze_audit.json)、[重载结果](run/reload.json)。从 jaredpalmer/kev-0.8b 发布权重与 Qwen3.5-0.8B-Base 开始。重训保留原先 354 条并加入 320 条新构造例。证据窗口最多 196 词。每批 4 组配对，标签平滑 0.08 以及权重 0.15 的 softplus(1+负例分数−正例分数)。
- [常规权重](run/epoch1) 的原始 logit 差至少 1.4375，[严格权重](run/epoch2) 至少 3.25。还要求不带 SFT 的 Qwen3-4B 在正反两种顺序下的 Yes 二选一概率均 ≥0.5，提示词见 [配置](research/frozen.json)。基线是 MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli，单向阈值为 0.8625534176826477。nli_both 使用双向最小值。kev1 指旧版第 1 轮，pilot 指旧版第 2 轮，只复算历史组。
- 记 v 为初版 Kev 对数几率，w 为重训 logit 差，q 为两方向 Qwen 对数几率的平均数，概率裁剪到 [1e-7, 1-1e-7]。fusion 为 v+q/3，v2_pair 为 w+q/3，blend 为 (w+v/3+q)/3。guard、guard_v2、guard_tight 分别要求初版、重训、严格重训通过且两个方向均通过，guard_qwen 仅要求两个方向均通过。布尔联合判定阈值显示为 1。严格联合对应 sensitivity.csv 中的 guard_retrained_strict。
- [逐项结果](details.csv)、[主表](metrics.csv)、[分组](groups.csv)、[与两种 NLI 的配对差值](paired.csv)、[AUC](auc_comparison.csv)、[探索性对照](sensitivity.csv)。test 是旧版测试，external 是 200 篇留出，public 是 515 篇补充，all_cross 合并后两者。分母为零时留空。历史按 split_group、泛化按 id 配对抽样一万轮。CSV 中比例以 0 到 1 存储，_pp 为百分点。
- [715 篇回放](cross_replay.csv) 和 [历史回放](replay/replay.csv) 均保留原始分母。name_only 只增加名称命中，name_instance 同时重算同一人物的有向相邻边和附加属性，实例对齐可能略微改变基线。_confirmed 只计两票接受且模型通过的活动，依赖事后标签。复算分数不能当成原 SFT 严格分数。
- 只读缓存判定可用 python apply_scores.py --input in.jsonl --output out.jsonl。每行提供 key、kev1、qwen_ab、qwen_ba、e1、e2，前三个分数为未舍入概率，e1 和 e2 分别为两轮的原始 logit 差。输出为各方法接受与否。命令要求新输出文件。

## 复现与检查

保留 outputs 内相对目录。压缩包含本轮两套适配器、判别头、公开预测、代码和必要的历史分数。没有打包大模型基座、SFT 权重、上轮 GPU 环境、受限材料或密钥。只审阅结果可直接打开 HTML。从原始预测重新回放和重新训练需要本机已有的 RYX/RL-test 目录、上一轮资源、WSL 模型目录及冻结的 SFT 评分快照。

在 outputs/kev_v2 目录下复算，Python 需 NumPy，涉及评分模块时使用 RL-test 的 .venv。分析前先保留当前结果副本。

~~~bash
python evaluate_round.py --public
python apply_scores.py --verify
python auc_comparison.py
python sensitivity.py
python verify_tables.py
python cross_replay.py
python ../kev_pilot/replay.py --decisions decisions.json --out replay
python make_audit_view.py
python ../cross_all/score_all.py
python ../cross_all/make_all_view.py
~~~

本机 WSL 的 ~/.venvs/sftrl 环境可按顺序执行 bash queue.sh 和 bash public_queue.sh。第一项执行准备、外部对照、训练、验证选择与重载核验，第二项只对补充集异名做判定。均使用 /tmp/ryx_kev_sft.lock。重新训练会写入对应运行目录，复现实验请使用独立副本。完整训练信息见 run/log.json。评估脚本按冻结文件指纹检查，换行格式需保持不变。

