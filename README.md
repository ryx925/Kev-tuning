# KEV 微调与活动名称语义判定

本仓库收录基于 [Kev-0.8B](https://huggingface.co/jaredpalmer/kev-0.8b) 的四轮微调、训练数据、损失消融、SFT 候选和逐对评分。实验判断同一人物下已对齐的两个活动名称，在原文中能否表示同一次活动。Qwen3-4B SFT 第 3 轮提供原始抽取，最终的 KEV 单模型实验只使用一个适配器和原有判别头。

[四轮报告](output/pdf) · [原始泛化结果](outputs/raw_generalization_20261228/README.md) · [最新单模型结果](outputs/kev_next/Kev实验汇总.csv) · [接受 F1 审计](outputs/kev_acceptance_audit_20261228/接受F1对照.csv) · [权重发布页](https://github.com/ryx925/Kev-tuning/releases/tag/kev-2026-12-28)

## 实验与文件

| 目录 | 实验内容 | 主要数据和结果 |
|---|---|---|
| [kev_pilot](outputs/kev_pilot/) | 初版训练、无上下文消融、NLI 对照 | [训练数据](outputs/kev_pilot/data/kev_train.jsonl) · [双票记录](outputs/kev_pilot/data/review.csv) |
| [kev_v2](outputs/kev_v2/) | 674 条构造训练数据、配对排序损失、双向 Qwen 联合判定对照 | [训练数据](outputs/kev_v2/v2_train.jsonl) · [逐对决策](outputs/kev_v2/details.csv) · [结果](outputs/kev_v2/metrics.csv) |
| [kev_solo](outputs/kev_solo/) | 1,492 条扩充数据、难例损失、分层优化、原判别头消融 | [训练数据](outputs/kev_solo/expanded.jsonl) · [模型导出](outputs/kev_solo/export/) |
| [kev_next](outputs/kev_next/) | 单模型续训、E1 至 E8、重复种子与阈值校准 | [SFT 训练候选](outputs/kev_next/sftdata/) · [分文体结果](outputs/kev_next/Kev分文体结果.csv) · [模型导出](outputs/kev_next/export/) |
| [原测试集回放](outputs/guard_v2_4b_test_261/) | 261 篇原始预测、严格和语义重计分 | [各项指标](outputs/guard_v2_4b_test_261/all_metrics.csv) |
| [接受判定核对](outputs/kev_acceptance_audit_20261228/) | 从原始复核票和分数重建混淆矩阵 | [逐对归类](outputs/kev_acceptance_audit_20261228/全部1054对判定及归类.csv) · [未获双票认可的接受项](outputs/kev_acceptance_audit_20261228/KEV接受但未获双票认可.csv) |

`outputs/` 保留实验当时的相对路径，方便逐表复算。下载后可用浏览器离线打开各目录的 `review.html`。原始数据与代码的来源见 [来源、许可和范围](SOURCES.md)。

## 无 GPU 复核

在仓库根目录运行，推荐 Python 3.12。第一条命令只用标准库，按原始投票核对全部 1,054 对并重写三份审计 CSV。其余复算使用 NumPy 等依赖，部分脚本会在原结果目录重建表格。请在干净的副本中运行，避免覆盖个人实验。

```bash
python -B outputs/kev_acceptance_audit_20261228/audit.py
python -m pip install -r requirements-check.txt
python -B outputs/kev_v2/apply_scores.py --verify
python -B outputs/kev_pilot/replay.py --self-test
python -B outputs/kev_v2/verify_tables.py
python -B outputs/kev_next/checks.py
python -B outputs/guard_v2_4b_test_261/recompute.py
```

## 指标如何解读

原测试集 261 篇中有 213 对异名活动，其中 121 对取得两次 AI 复核的一致接受或拒绝票。另有跨文体的 715 篇公开数据（200 篇留出、515 篇补充），包含 841 对异名活动，其中 562 对取得一致正负票。两个集合分别报告。335 篇受限文本没有进入推理或计分。

| 接受 F1 | 原测试 121 对 | 泛化 562 对 |
|---|---:|---:|
| 单向 NLI | 41.07% | 37.33% |
| 第二轮单独 KEV | 60.47% | 63.96% |
| 第二轮 KEV 与双向 Qwen 联合判定 | 58.54% | 61.33% |

表中为第二轮的固定阈值对照。最新单模型常规档 E3_10 第 48 步在公开合并集上接受 F1 为 59.96%，误收 34/220。详见[单模型实验说明](outputs/kev_next/README.md)。

- 接受 F1 = 2TP / (2TP + FP + FN)。两次复核均拒绝但模型接受时记 FP。错配 X、分歧 D、存疑 U 单列。复核来自 AI，可能存在共同偏差。部分实验重复使用过测试集。
- 整链严格 micro-F1 衡量原始 SFT 抽取。自动语义重计分会把误收也算入命中，`_confirmed` 仅保留事后两票认可的放行项。重计分不改变原始 SFT 输出。

## 运行单模型

[权重清单](weights.json) 记录各文件摘要和重复路径。发布包包含项目微调的 LoRA、原判别头参数及各步快照。基座和原始上游权重使用固定版本下载。GPU 训练细节和启动顺序见[续训说明](outputs/kev_next/README.md)。

### 恢复权重与推理

使用 Python 3.12 和支持 BF16 的 CUDA 环境。原始实验使用 PyTorch 2.11.0+cu128，主要包版本记录在 [GPU 环境清单](requirements-gpu.txt)。如已有对应的 PyTorch 环境，可安装其余依赖并使用仓库内的下载脚本。

```bash
python -m pip install -r requirements-gpu.txt
python -B outputs/kev_pilot/fetch.py
python download_weights.py --preset main
python download_weights.py --preset main --verify-only
python outputs/kev_next/export/main/judge.py --input outputs/kev_next/export/main/example.jsonl --output scored.jsonl
```

第一条下载命令会从上游取回发布版 Kev 和 Qwen3.5-0.8B-Base，并按本地清单校验。已有基座时，可跳过 `fetch.py`，向 `judge.py` 传入 `--base /path/to/Qwen3.5-0.8B-Base`。输出文件名需尚不存在。

| 目标 | 恢复命令 | 目录 |
|---|---|---|
| 常规 E3_10 | `python download_weights.py --preset main` | [main](outputs/kev_next/export/main/) |
| 中间阈值、严格档、补充实验 | `--preset mid`、`--preset tight`、`--preset E8` | [kev_next/export](outputs/kev_next/export/) |
| 第二轮 KEV | `--preset v2` | [kev_v2/run/epoch1](outputs/kev_v2/run/epoch1/) |
| 单模型损失消融 | `--preset solo`、`solo-tight`、`solo-head`、`solo-head-tight` | [kev_solo/export](outputs/kev_solo/export/) |
| 全部 122 个权重文件路径 | `python download_weights.py --all` | 各轮原始路径 |

同一文件在训练和导出目录可能重复出现。37 个发布包按内容去重，下载约 900 MB。手动下载后可加 `--from-dir /path/to/packages` 离线恢复。脚本只在校验通过后使用文件，遇到不匹配的已有权重时会停止。仅复算已保存的评分无需下载权重。

### 查看与复现实验

- 用 [1,054 对明细](outputs/kev_acceptance_audit_20261228/全部1054对判定及归类.csv) 核对单个预测。文件中列出参考活动、候选、两次复核、每种方法的接受决定和 TP、FP、FN、TN 归类。
- 用 [训练配置与损失设计](outputs/kev_next/README.md) 重建单模型实验。每轮使用相应目录中的脚本与输入，建议在工作副本中执行，并避免并发启动多个显存作业。
- 查询 715 篇具体样本时，请在本地打开 [逐篇复核页面](outputs/raw_generalization_20261228/逐篇复核.html)。原始投票和计分记录都可通过候选键关联。
