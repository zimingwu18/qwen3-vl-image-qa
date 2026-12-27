# Qwen3-VL Image QA: Evidence Localization and Adaptive Cropping

[![简体中文](https://img.shields.io/badge/%E8%AF%AD%E8%A8%80-%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-blue)](README.zh-CN.md) · [Experiment summary](results/README.md) · [![MIT license](docs/assets/license-mit.png)](LICENSE) · [![CPU CI](https://github.com/zimingwu18/qwen3-vl-image-qa/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/zimingwu18/qwen3-vl-image-qa/actions/workflows/ci.yml) · [![Release](https://img.shields.io/github/v/release/zimingwu18/qwen3-vl-image-qa)](https://github.com/zimingwu18/qwen3-vl-image-qa/releases/latest)

An applied multimodal ML project that uses Qwen3-VL and LoRA to improve visual evidence localization and evaluates adaptive cropping for visual question answering.

![Recorded 2B request: the model locates the C07 nameplate, reads VX-4827 from the crop, and finishes in 6.91 seconds](docs/assets/demo-en.png)

*Real inference on an RTX 5070 using a project-drawn nameplate test image. The yellow box, crop and timings belong to the same request.* [Input image](examples/demo-input.png) · [Full capture](examples/demo-capture.json)

**Coordinate supervision improved localization.** With the JSON output format, training examples and input tokens held fixed, enabling coordinate-token loss raised Qwen3-VL-2B mean IoU from **0.176 to 0.412** on 509 held-out TextVQA questions. The paired gain was **+0.236**, with a 95% CI of **[+0.208, +0.264]**. Answer exact match rose from 64.24% to 67.78%. Both runs used the same training seed.

**The grounding gain did not replicate on GQA.** With the existing 4B adapters on 237 GQA questions, evidence LoRA scored **−0.010** mean IoU relative to answer LoRA, with a 95% CI of **[−0.048, +0.028]**.

**Adaptive cropping lowered tail latency and accuracy.** Compared with high-resolution full-frame inference on the fixed 200-question HR-Bench 4K cycle, adaptive cropping reduced end-to-end P95 from **3.42 s to 2.07 s**, with accuracy falling from **72.5% to 61.0%**. All correct choices in this cycle occupy position A, which may bias absolute accuracy.

[Ablation and transfer metrics](results/local-5070/metrics.json) · [Serving metrics](results/full-eval/metrics.json) · [Scoring limitations](results/full-eval/README.md)

## Quick start

Extract the source archive or enter a source checkout. Run the following from its root with Python 3.11 and access to PyPI for installation. Replay and tests use only a CPU and loopback HTTP.

Linux / macOS

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-common.txt
.venv/bin/python -m examples.replay
.venv/bin/python -m unittest discover -s tests -v
```

Windows PowerShell (`python` must resolve to Python 3.11)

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

The CPU example replays a separate [archived 4B trace](examples/trace.json). It serves the recorded model replies as SSE to the HTTP client. The router recomputes the crop, image sizes and second request on a blank canvas. The output JSON keeps the GPU trace under `source_trace` and local execution under `local_replay`.

## How it works

- **Matched-format post-training ablation.** Two 2B LoRA runs share the examples, JSON targets and input tokens. Only the coordinate-token loss changes. Tokenizer offsets locate coordinate tokens. Paired metrics use an image-disjoint holdout.
- **Area-based routing.** Predict an evidence box and a provisional answer from the low-resolution image. Re-read the crop if a valid box covers at most 25% of the image or if a valid box is available and the provisional answer is invalid. Controls include low- and high-resolution full frames, always-crop and an annotation-box diagnostic.
- **Request-level instrumentation.** Record first content timing, final-stage first content timing, end-to-end P50/P95, throughput and failures. A separate vLLM ablation toggles KV prefix reuse.

## Result figures

![Mean IoU for the TextVQA coordinate-loss ablation and GQA transfer study](docs/assets/localization-en.png)

![End-to-end P95 and accuracy for four inference strategies](docs/assets/latency-en.png)

Increasing 4B crop padding from 15% to 35% per side changed correct answers from **362/509 to 368/509**, a paired difference of +1.18 percentage points with a 95% CI of [−0.97, +3.37] points. The serving benchmarks use vLLM. The demo above measures a single local Transformers request.

[Local grounding study](results/local-5070/README.md) · [Accuracy vs. P95](results/full-eval/accuracy-p95.png) · [Throughput over concurrency](results/full-eval/throughput-concurrency.png) · [Cache measurements](results/followup/README.md) · [Serving evaluation and limits](results/full-eval/README.md)

## Reproduce

- **CPU replay and regression checks** use the quick-start commands. The [live capture and figure instructions](docs/reproduce.md#capture-the-readme-demo) cover the source image, model revision and chart font.
- **GPU training, live inference and evaluation** follow the [reproduction guide](docs/reproduce.md) for Linux/CUDA setup, data preparation and commands. Use the recorded configs to rebuild the historical workloads and adapters.
- The [experiment summary](results/README.md) documents sample sizes, evaluation conditions and measured results.

## License and sources

Project code is [MIT-licensed](LICENSE). The project drew the demo image. Qwen3-VL weights and Visual CoT annotations remain under their upstream terms. Obtain TextVQA, GQA / Visual Genome and HR-Bench assets and model weights from their original providers. [Source and license notes](docs/sources.md)
