# Online Serving Evaluation

Benchmarked with Qwen3-VL-4B, evidence LoRA, vLLM BF16 and a single RTX 4090 D. Reported P95 latency includes client-side image handling and all model calls. HR-Bench 4K uses a fixed 200-question cycle at concurrency 1.

| Strategy | Accuracy | End-to-end P95 |
| --- | ---: | ---: |
| Low-res full frame | 54.5% | 0.39 s |
| High-res full frame | 72.5% | 3.42 s |
| Always crop | 59.5% | 2.83 s |
| Adaptive crop | 61.0% | 2.07 s |

All correct choices in this fixed cycle occupy position A, so absolute accuracy may reflect option-position bias. After adding a relaxed scorer that also accepts exact matches against the full option text, adaptive cropping remained **12.0 percentage points** below high-resolution full-frame inference.

[Serving metrics](metrics.json) · [Strategy comparison figure](../../docs/assets/latency-en.png) · [Throughput over concurrency](throughput-concurrency.png)
