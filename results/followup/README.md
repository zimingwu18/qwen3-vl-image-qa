# Grounding and Prefix-Cache Comparisons

On 509 held-out TextVQA questions, the 4B answer LoRA and evidence LoRA achieved mean IoU scores of **0.361** and **0.459**, respectively. The image-clustered paired difference is **+0.097**, 95% CI **[+0.076, +0.119]**. Note that this earlier 4B comparison varied both the supervision objective and the output format.

The vLLM prefix-cache comparison held the 4B base model, high-resolution full-frame strategy and concurrency 4 fixed across cold and warmed runs with prefix caching toggled. Under warmed conditions, enabling prefix caching reduced API TTFT P50 by **6.0%**, reduced end-to-end P95 by **5.4%**, and increased throughput by **4.0%** on a repeated-image multi-question workload.

[Localization figure](localization.png) · [Cache comparison figure](cache.png)
