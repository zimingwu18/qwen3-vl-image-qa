# v0.1.0 · Qwen3-VL Image QA: Evidence Localization and Adaptive Cropping

First source release of an applied multimodal ML project for visual evidence grounding and adaptive cropping with Qwen3-VL.

- Replay a recorded two-call 4B request through the live HTTP/SSE client and crop router on CPU.
- Inspect a separate 2B RTX 5070 capture with the actual test image, evidence box, crop, answer and timings in the bilingual README figures.
- Run matched-format coordinate-loss LoRA ablations, compare grounding across domains, and evaluate full-frame and crop-based inference.
- Inspect the short experiment summary and aggregate metrics. On 509 held-out TextVQA questions, 2B mean IoU increased from 0.176 to 0.412 with coordinate loss. The original 4B adapters did not reproduce this gain on the GQA sample. The best tested crop padding had an accuracy interval that included zero.
- Inspect the vLLM latency, concurrency and KV prefix-cache results, including the HR-Bench fixed-option-position limitation.

## Install and run the first example

Download and extract `qwen3-vl-image-qa-v0.1.0.zip`. Enter the extracted project directory with Python 3.11.

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-common.txt
.venv/bin/python -m examples.replay
```

On Windows PowerShell use `python -m venv .venv` and `.venv/Scripts/python.exe` for the next two commands. Expect `Replay OK: answer=A, crop=true, route=small_box, calls=2` and `runs/replay.json`. The GPU workflows use upstream weights and data acquired separately. See the two READMEs for setup and the repository LICENSE for code terms.

## 中文摘要

首个源码版本包含真实请求的 CPU 回放、坐标损失消融、裁图扩边对照、GQA 跨来源验证及 vLLM 推理评测。解压源码包，在项目根目录按中文 README 安装并运行 `python -m examples.replay`。预期输出包含 `answer=A`、`crop=true`、`calls=2`。
