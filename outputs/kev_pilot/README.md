# Kev-0.8B 活动名称接受性试验

两轮 AI 独立复核的一致票作为代理参考。历史测试集已有过诊断，未设新封存集。这里的微调是真实 GPU 训练，训练标签来自构造。没有改写原始 SFT 预测或上线奖励函数。

## 先看结果

- 双击 [复核页](review.html)，选择“测试”后可筛出误收、误拒、放过的误配和分歧。编号 71 与 100 是同一次核对粮袋，后一条把管理员与助手的关系写反。
- [冻结选择](locked.json) 与 [六组主指标](metrics.csv) 按 method 和 group 查找。test 是 121 对共识样本。test_real 和 test_generated 区分原文来源，两类候选均为已有模型真实生成。challenge 为另造的 48 组正反对照。
- [逐对结果](per_candidate.csv) 的 Y 表示可接受，N 表示同一目标但名称错误，X 表示不同活动，U 为存疑，D 为两次复核分歧。仅 Y、N 进入主指标。两次 AI 复核使用相同判定口径，可能有共同偏差。121 条测试共识样本有简短理由，420 等边界样本值得人工复核。
- [优先复查](review_priority.csv) 列出误放、误拒及其他未获共识支持的放行。模型只读取原文窗口、人物、参考和候选，推理输入不携带票、编号或理由。
- [整链回放](replay.csv) 和 [逐段回放](replay_rows.csv) 使用 261 条同版测试预测，包含 12 条无效输出。strict 是原评分，strict_instance 只替换边匹配。name_only 只补名称，name_instance 还核验边的两个实例、方向、人物与相应属性。overall_fixed_attrs 保持原出行属性分。带 _confirmed 的方法仅保留通过且两票 Y 的候选，reference_Y 使用所有 Y，二者均依赖事后复核，不能直接用于线上。回放增加得分不等于更好的抽取。
- [初始配对覆盖](alignment_probe.csv) 参照旧实验 semantic_methods_4b_2173ed7_20261223 的 4,564 个测试候选组合。已逐条核对原预测和金标。旧票与本轮判定标准不同，只作诊断，未用于构造、训练或定阈值。

## 取数、训练和阈值

历史 SFT 使用 activity_chains_refined_20261217，训练、验证、测试为 1,167 / 249 / 261。没有把报告中 12 月 22 日版的金标接到另一版模型输出上。见 [指纹](data/hashes.json)。训练、验证、测试 split_group 与全文哈希不交叉，不保证所有书目均隔离。测试与验证中没有完全相同的人物、参考名、候选名三元组。自动配对沿用原人物和节点映射，异名必须共享地点、开始时间或时长之一才会进入本试验。424 对只是该路径覆盖的异名。

[构造训练对](data/train_pairs.jsonl) 每个目标一正一负，256 个事件共产生 512 条。160 个活动来自训练集，其中 100 个为真实原文，60 个为合成原文。采用动词替换、地点补删和地点替换。另构造 96 个事件，让相同名称在两种证据下得到相反标签。训练对未经逐条人工确认。窗口以参考名与原文词汇重合度定位，至多 115 词。28 个地点扩写正例有 12 个地点未逐字落在窗口内，整段中均可查到。另 28 个缩写中有 5 个地点只出现在完整原文和参考中。详见 [窗口审计](data/place_window_check.csv)。这是弱监督试验的限制。

[对照样本](data/challenge.jsonl) 使用另一组动作、人名和文本模板，共 48 个事件、96 条。交换同一人的活动日或地点，一组的两条预测都正确才通过。对同一个无原文输入，配对的两种原文要求相反答案，因此无原文组无法同时答对两个上下文。不能把此项的 48/48 外推到自然候选。

每个方法根据 [方案](plan.json) 在 135 个验证共识样本上选阈值。先满足 FPR ≤ 10%，再依次最小化 FN、FP，优先更早轮次和更高阈值。批量生成了不带标签的全体分数，选择函数仅读取验证共识，选定后再计算测试指标。测试标签未用于选择。误拒率为 FN/(TP+FN)，误收率为 FP/(FP+TN)，接受类 F1 为 2TP/(2TP+FP+FN)。[按来源组重采样](bootstrap.csv) 的 diff 是 method 减 vs。另有 [5% 和 20% 约束](sensitivity.csv)、[阈值舍入风险](rounding_diagnostic.csv) 和 [同一候选的变化](paired_changes.csv)。比例均以 0 到 1 存储。

## 模型与硬件

- [Kev 原模型](https://huggingface.co/jaredpalmer/kev-0.8b/tree/bf75a6a8848ea6960ff2ed108d9ed44c2941174f) 和 [Qwen 基座](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base/tree/dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68) 已按仓库指纹校验。resources 下保存模型与代码，采用 [Kev 项目](https://github.com/jaredpalmer/kev) 的 api.py 和 model.py，脚本散列见 runs/kev/log.json，授权文件见 resources/LICENSE。使用自编训练循环，核对全部 372 个 LoRA 张量和指针头，训练 11,347,456 个参数，未合并基座。原版温度 2.3510958，微调后为 1，无额外校准。
- 本机 WSL Ubuntu 24.04、RTX 5060 Ti 16 GB，PyTorch 2.11.0+cu128、Transformers 5.17.0、PEFT 0.21.0。Kev 采用 FP32 权重、BF16 自动混合精度和梯度检查点，AdamW，学习率 2e-5，权重衰减 0.01，批量 8，2 轮，每轮 64 次更新。无超长过滤。第 1 次未启用检查点时显存不足，重启从发布权重开始。原始失败记录保留在 initial_oom.log。
- NLI 使用项目已有 MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli，提交 6f5cf0a2b59cabb106aca4c287eed12e357e90eb。仅看参考到候选的蕴含概率。监督对照用相同四字段和训练标签，将中立与矛盾合并为拒绝，全参数微调。最初半精度训练梯度异常，改为 FP32 完整重训，未微调 NLI 的 FP16 分数文件与重跑逐字节一致。
- 选中的 Kev 适配器与判别头位于 [runs/kev/epoch2](runs/kev/epoch2)。重新加载用 predict.py，保留完整阈值和批次设置。该模型是研究用检查点。没有执行 GRPO 更新。

## 在当前机器复现

在 WSL 的本目录运行。已有 GPU 作业通过同一文件锁串行。以下只做复核，前两行启动环境。

~~~bash
source ~/.venvs/sftrl/bin/activate
cd outputs/kev_pilot
python review.py
python quality.py
python analyse.py
python diagnose.py
python replay.py
python make_view.py
HF_HUB_OFFLINE=1 flock /tmp/ryx_kev_sft.lock python predict.py --check
~~~

如需重新训练，在复制的工作区中先运行 prepare.py、build.py，再运行 bash run_gpu.sh kev deberta nocontext，最后重复上述分析。训练会覆盖同名实验输出。保留原验证与测试预测、两份 rater 文件、test_reasons.csv、评分代码和模型目录。fetch.py 在 Windows 端读取已保存的两个版本清单，用于重新校验或补取资源。训练和推理不需要向外部发送样本。
