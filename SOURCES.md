# 数据、模型和实验范围

## 材料与授权记录

- 原始训练、验证和测试分区及评分代码来自 [ryx925/RL-test，2173ed7](https://github.com/ryx925/RL-test/tree/2173ed7713467e3dec40ceb867ed31626d91bed0)。[修订数据说明](RL-test/datasets/activity_chains_refined_20261217/README.md) 记录 1,167 篇训练、249 篇验证、261 篇测试的划分。本仓库只随附 KEV 相关的项目子集。
- 跨文体材料来自 [RL-test 跨文体集，57daf5f7](https://github.com/ryx925/RL-test/tree/57daf5f7a538599cdcc27616a26db58494deaf40/datasets/activity_chains_cross_genre_20261226)。公开合集用于非商业研究。请保留 [来源与许可说明](outputs/cross_all/input/sources/README.md)、[715 篇逐篇署名](outputs/cross_all/input/sources/attribution_715.csv) 和随附许可文本。各篇及相关节选、改编适用各自的许可，包括 bike 来源的 CC BY-NC-SA 4.0 和 aud、sam 来源的 CC BY-NC 4.0。英国公共部门材料含有按 Open Government Licence v3.0 授权的公共部门信息。来源机构未为本项目背书。
- 原始语料经过分段、去除模板、活动链预标注及部分复核。评分按具体版本记录。受限的 335 篇语料、加密包及密钥均不随仓库分发。部分原始文档和校验清单保留上游的完整文件名与历史运行环境路径。
- [上游 Kev](https://github.com/jaredpalmer/kev) 的接口与代码保留在 [resources](outputs/kev_pilot/resources/)，附原 [Apache 2.0 许可](outputs/kev_pilot/resources/LICENSE) 和 [模型卡](outputs/kev_pilot/resources/kev.md)。项目训练在其适配器和原生判别头上继续优化。源模型与基座版本见 [kev.json](outputs/kev_pilot/resources/kev.json) 和 [qwen.json](outputs/kev_pilot/resources/qwen.json)。这些上游许可各自适用，未对所有语料一并重新授权。
- 原始 Qwen、出版版 Kev、DeBERTa 对照模型及 4B SFT 的完整模型文件不打包。保留 KEV 微调参数、对照模型输出、预测分数、核心训练记录和配置。可再生的 GPU 张量缓存、临时下载、运行控制台日志、重复压缩包和虚拟环境未随附。

## 快照说明

报告中的机器路径、历史发布状态及独立压缩包说明指当时的本地实验。GitHub 目录保留相对布局。为便于本地复核，初版候选生成脚本读取随附的第 3 轮验证及测试结果，第二轮校验脚本兼容两种路径分隔符。模型原始输出、投票、冻结阈值和指标口径没有改动。全部结果按已有实验归档，本次整理没有重新训练。

历史报告和离线页面依赖本地文件与浏览器。完整 GPU 重跑还需要对应的 CUDA 环境、上游基座和本地外部模型。评分审计可直接读取保留的原始分数。
