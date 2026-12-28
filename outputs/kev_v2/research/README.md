# Kev 与双向 Qwen 名称判定

只使用历史验证侧及其固定打分做方法探索。未在本目录运行 GPU 或测试评估。[validation_scores.csv](validation_scores.csv) 保存 135 对验证共识样本的分数和判定。[validation_summary.csv](validation_summary.csv) 为普通验证和按来源组留一汇总。[held_by_group.csv](held_by_group.csv) 记录各组独立阈值。

## 冻结规则

K 为原 Kev 有原文第 1 轮分数。A、B 为未加载 SFT 适配器的 Qwen3-4B 分别以参考名在前和候选名在前作答 Yes 的概率，输入包含人物和两个名称，不给原文。将每个概率限制在 0.0000001 到 0.9999999，计算自然对数赔率 L(p)。双向 Qwen 单独打分 Q = (L(A) + L(B)) / 2。融合分数 S = L(K) + Q / 3。K 单独判定仍用原始概率。

没有重训权重。选择较早轮次有助降低分数饱和，以 L(K) 为主再加入降权的双向一致性信息。各方法用同一批验证样本独立选择阈值，限定误收率至多 10%，优先多命中，其次少误收，最后选最高阈值。按大于等于判定。严禁先将分数舍入。跨来源成绩需要重新评估。本目录选择公式前比较过多种组合，见 [exploration.csv](exploration.csv)，按组留一只重选阈值，不能视为独立检验。

| 方法 | 验证 TP / FP | 按组留一 TP / FP | 按组留一正类 F1 |
| --- | ---: | ---: | ---: |
| 单向 NLI | 40 / 3 | 37 / 3 | 52.86% |
| Kev 第 1 轮 | 53 / 3 | 52 / 4 | 66.67% |
| 双向 Qwen | 64 / 3 | 60 / 5 | 72.73% |
| 融合 | 70 / 1 | 69 / 1 | 81.18% |

验证 100 对共识接受、35 对共识拒绝，20 个来源组。融合在另行检查的 54 对明确误配中没有放行，19 对分歧中放行 2 对，3 对存疑中没有放行。可用的负例较少，仍需检查新来源风险。两个 Qwen 方向各有 55 个概率精确等于 1，分数用于排序，不宜作为准确校准的概率。

## 外部输入

仅复制 strategy.py 和 frozen.json 即可从外部分数判定。用 Python 3 运行下列命令。

~~~bash
python -B strategy.py --input validation_forward.jsonl --output validation_choices.jsonl
~~~

输入每行包含唯一 key 及数值 kev1、qwen_ab、qwen_ba，可以附加单向 nli。输出字段名由方法名加 _score 或 _accept 构成。方法名为 fusion、qwen_pair、kev1、nli。也可调用 strategy.score_one(kev1,qwen_ab,qwen_ba,nli)。策略保存的 Qwen 提示词和散列来自 outputs/semantic_methods_4b_2173ed7_20261223/qwen.py 及其 qwen.json，逐字内容见 [frozen.json](frozen.json)。Qwen 输入如下。

~~~python
messages = strategy.qwen_message(a, b, actor)
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
ids = tokenizer.encode(text, add_special_tokens=False)
~~~

先按 a 为参考名和 b 为候选名执行，再反向执行。已配对人物同名时 actor 为该名，不同则为“预测名 / 参考名”。Qwen 使用原项目 Qwen3-4B BF16 权重，禁用思考模式。对最后一个非填充位置只取 Yes 和 No 两个 token 的 logits，以 float32 计算两项 softmax，取 Yes 概率。原分词器对应 token 为 9454、2753。旧评估有公共前缀缓存，批次与缓存实现变化可能改变极端概率。验证分数来自既有模型独立前向缓存。

如保留历史输出和原目录结构，可运行 python -B validate.py 重新验证。metrics.py、explore.py、exploration.csv 是开发阶段比较记录，重跑开发脚本需 NumPy 和 SciPy。新版判定额外依赖两次 4B 前向，成本不等同于单独 Kev。
