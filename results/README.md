# 实验摘要 / Experiment summary

- **坐标损失消融 / Coordinate-loss ablation.** On 509 held-out TextVQA questions, the matched-format 2B experiment increased mean IoU from **0.176 to 0.412**. Paired difference **+0.236**, 95% CI **[+0.208, +0.264]**. Both arms used one shared training seed. [汇总指标 / Aggregate scores](local-5070/metrics.json)
- **跨来源验证 / Transfer.** The original 4B evidence LoRA did not reproduce the localization gain on 237 GQA questions. [方法与口径 / Conditions](local-5070/README.md)
- **裁图取舍 / Cropping trade-off.** Adaptive cropping lowered P95 from **3.42 s to 2.07 s** and accuracy from **72.5% to 61.0%** against high-resolution full-frame inference on the fixed HR-Bench 4K sample. [口径与限制 / Evaluation and limits](full-eval/README.md)
- **推理缓存 / Serving cache.** The warmed prefix-cache comparison showed a **5.4%** lower end-to-end P95 in the sampled setup. [对照 / Comparison](followup/README.md)
