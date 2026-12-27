# Experiment Summary

- **Coordinate-loss ablation.** On 509 held-out TextVQA questions, the matched-format 2B experiment increased mean IoU from **0.176 to 0.412** (paired difference **+0.236**, 95% CI **[+0.208, +0.264]**). Both arms used one shared training seed. [Aggregate scores](local-5070/metrics.json)
- **Cross-source transfer.** The original 4B evidence LoRA did not reproduce the localization gain on 237 GQA questions. [Study conditions](local-5070/README.md)
- **Adaptive cropping trade-off.** Adaptive cropping lowered end-to-end P95 from **3.42 s to 2.07 s** and accuracy from **72.5% to 61.0%** against high-resolution full-frame inference on the fixed HR-Bench 4K sample. [Evaluation and limits](full-eval/README.md)
- **Serving prefix cache.** The warmed prefix-cache comparison showed **5.4%** lower end-to-end P95 in the sampled setup. [Comparison](followup/README.md)
