# Qwen3-VL 图像问答：证据定位与按需裁图

[![English](https://img.shields.io/badge/Language-English-blue)](README.md) · [实验摘要](results/README.md) · [![许可证 MIT](docs/assets/license-mit-zh.png)](LICENSE) · [![CPU CI](https://github.com/zimingwu18/qwen3-vl-image-qa/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/zimingwu18/qwen3-vl-image-qa/actions/workflows/ci.yml) · [![Release](https://img.shields.io/github/v/release/zimingwu18/qwen3-vl-image-qa)](https://github.com/zimingwu18/qwen3-vl-image-qa/releases/latest)

一个基于 Qwen3-VL 的多模态应用算法项目：用 LoRA 改进视觉证据定位，并评估按需裁图对图像问答的影响。

![实际推理轨迹：Qwen3-VL-2B 从整图找到 C07 铭牌，裁图后读出 VX-4827，端到端 6.91 秒](docs/assets/demo-zh.png)

*项目自制的铭牌图，RTX 5070 实际推理。黄框、复答裁图和耗时均来自同一次运行。* [输入原图](examples/demo-input.png) · [完整运行记录](examples/demo-capture.json)

**坐标监督提高了定位质量。** 固定 JSON 输出格式、训练样本和输入 token，只开关坐标 token 的损失。Qwen3-VL-2B 在 509 道 TextVQA 留出题上的平均 IoU 从 **0.176 提高到 0.412**，配对差 **+0.236**，95% CI **[+0.208, +0.264]**。答案精确匹配率从 64.24% 提高到 67.78%。两组训练使用同一个随机种子。

**GQA 跨来源收益未复现。** 用已有的 4B adapter 评估 237 道 GQA 题，证据框 LoRA 相对答案 LoRA 的平均 IoU 配对差为 **−0.010**，95% CI **[−0.048, +0.028]**。

**按需裁图缩短尾延迟，准确率也下降。** 在 HR-Bench 4K 的 200 题固定轮次中，相比高分辨率全图，按需裁图将端到端 P95 从 **3.42 s 降至 2.07 s**，准确率从 **72.5% 降至 61.0%**。该轮次的正确选项位置均为 A，绝对准确率可能受选项位置偏差影响。

[消融与跨来源指标](results/local-5070/metrics.json) · [在线评测与计分复查](results/full-eval/README.md)

## 快速开始

解压源码包或进入源码检出目录，在仓库根目录执行。使用 Python 3.11，首次安装需要访问 PyPI。回放和测试只用 CPU 与本地回环 HTTP。

Linux / macOS

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-common.txt
.venv/bin/python -m examples.replay
.venv/bin/python -m unittest discover -s tests -v
```

Windows PowerShell（`python` 指向 Python 3.11）

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements-common.txt
.venv/Scripts/python.exe -m examples.replay
.venv/Scripts/python.exe -m unittest discover -s tests -v
```

```text
Replay OK: answer=A, crop=true, route=small_box, calls=2
Saved runs/replay.json
```

CPU 示例回放另一条 [4B 归档轨迹](examples/trace.json)。它把记录中的模型响应作为 SSE 发给 HTTP 客户端，路由器在空白画布上重新计算裁框、图像尺寸和第二次调用。输出 JSON 分开记录 GPU 归档轨迹 `source_trace` 与本机回放 `local_replay`。

## 核心机制

- **固定输出格式的后训练消融。** 两组 2B LoRA 使用相同训练样本、JSON 目标和输入 token，仅开关坐标 token 的损失。依据 tokenizer 偏移映射识别坐标 token。在图像级去重的留出集上报告配对结果。
- **基于框面积路由。** 先用低分全图输出证据框与初答。合法框占比不超过 25%，或有合法框但初答无效时，裁图并复答。可对照低分全图、高分全图、总是裁图以及人工框诊断。
- **按请求分解指标。** 保留首内容时间、最终调用首内容时间、端到端 P50/P95、吞吐量与失败率。缓存对照单独切换 vLLM 的 KV 前缀复用。

## 结果图表

![TextVQA 坐标消融和 GQA 跨来源定位的平均 IoU](docs/assets/localization-zh.png)

![四种推理策略的端到端 P95 与准确率对照](docs/assets/latency-zh.png)

4B 裁图扩边从每侧 15% 增至 35% 后，正确数由 **362/509 增至 368/509**，配对差为 +1.18 个百分点，95% CI 为 [−0.97, +3.37] 个百分点。在线延迟来自 vLLM 服务评测，首屏演示耗时来自本地 Transformers 单请求。

[本地指标与置信区间](results/local-5070/README.md) · [在线评测与限制](results/full-eval/README.md) · [吞吐量图](results/full-eval/throughput-concurrency.png) · [缓存对照](results/followup/README.md)

## 复跑

- **CPU 回放与回归**使用上面的命令。[首屏实测复跑与图表生成](docs/reproduce.md#capture-the-readme-demo)提供输入、权重版本和绘图字体配置。
- **GPU 训练、在线推理与评测**见[复跑手册](docs/reproduce.md)。手册给出 Linux/CUDA 环境、模型与数据准备、训练、在线示例和跑分命令。完整历史对照需按公开实验口径重建数据和 adapter。
- [实验摘要](results/README.md)汇总主要实验条件、样本口径与指标结果。

## 许可与来源

项目代码采用 [MIT](LICENSE)，首页输入图由本项目绘制。Qwen3-VL 权重与 Visual CoT 标注各自遵循上游条款。TextVQA、GQA / Visual Genome 和 HR-Bench 图像、题库及模型权重需从各自上游取得。[来源和许可证说明](docs/sources.md)
