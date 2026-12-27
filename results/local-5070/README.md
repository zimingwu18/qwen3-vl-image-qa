# Visual Grounding Studies

A matched-format coordinate-loss ablation was run on an RTX 5070 with Qwen3-VL-2B, holding training examples, inputs and JSON targets fixed while toggling coordinate-token loss. On 509 held-out TextVQA questions, mean IoU rose from **0.176 to 0.412** and exact answer match rose from **64.24% to 67.78%**. The paired mean IoU difference is **+0.236**, with an image-clustered bootstrap 95% CI of **[+0.208, +0.264]**. Both runs used the same training seed.

On an independent holdout of 237 GQA questions, the existing 4B base model, answer LoRA and evidence LoRA achieved mean IoU scores of **0.468**, **0.464** and **0.454**, respectively. The paired difference for evidence LoRA relative to answer LoRA is **−0.010**, 95% CI **[−0.048, +0.028]**, so the grounding gain did not replicate on this dataset.

In the 4B crop-padding check on the 509 held-out TextVQA questions, expanding padding from 15% to the validation-selected 35% per side increased correct answers from **362 to 368** (paired difference **+1.18 percentage points**, 95% CI **[−0.97, +3.37]** percentage points).

[Aggregate metrics](metrics.json) · [Localization comparison figure](../../docs/assets/localization-en.png)
