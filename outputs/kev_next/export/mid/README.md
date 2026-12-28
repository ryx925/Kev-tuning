# Kev 单模型判别器 · mid

训练组 E3_10，第 48 步，阈值 2.109375。加载单一 LoRA 和原生判别头。使用 Kev 自身的 Qwen3.5-0.8B-Base 权重，版本 dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68，基座未打包。无外部判别器、检索、生成或集成。结果为未校准的 logit 分差。

输入为 UTF-8 JSONL，每行提供唯一 key、英文正文 text、行动人 actor、参考名 g、候选名 p。窗口按参考名和行动人定位。仅适用于已有配对的活动名称，不执行抽取、配对或修补漏抽。一次只选一个目录，各档单独使用。

在本机 WSL 本目录调用以下命令，输出文件需尚不存在。

~~~bash
source ~/.venvs/sftrl/bin/activate
flock /tmp/ryx_kev_sft.lock python -B judge.py --input example.jsonl --output local_result.jsonl
~~~

移到其他目录时额外指定 --base 指向已下载的对应基座。需要 CUDA、PyTorch、Transformers、PEFT 和 Kev 接口依赖，原始版本见 ../../E1/log.json。训练数据可能含构造标签和 SFT 候选，验证票来自 AI 复核，仅供离线研究。
