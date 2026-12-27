# Sources and licenses

| Material | Upstream and terms |
| --- | --- |
| This repository | [MIT](../LICENSE) for project code. The README demo uses a project-drawn test image and real model inference. [Image](../examples/demo-input.png) · [Capture](../examples/demo-capture.json) |
| Figure typography | Rendered with [Noto Sans SC](https://github.com/google/fonts/tree/main/ofl/notosanssc), licensed under the SIL Open Font License. The font is loaded from a local installation. |
| Qwen3-VL | Apache-2.0 as marked by the [upstream project](https://github.com/QwenLM/Qwen3-VL) and the [2B](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) and [4B](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) model cards. |
| Visual CoT annotations | The upstream card lists Apache-2.0. Source images retain their own terms. [Visual CoT](https://huggingface.co/datasets/deepcs233/Visual-CoT) |
| TextVQA | The official download page specifies CC BY 4.0 and attribution guidance. [TextVQA downloads](https://textvqa.org/download/) |
| GQA / Visual Genome | Obtain metadata and source images from their respective providers and follow each dataset’s terms. [GQA](https://cs.stanford.edu/people/dorarad/gqa/download.html) · [Visual Genome](https://visualgenome.org/) |
| HR-Bench 4K | The upstream card marks the license as `other`. The source package contains derived metrics, sample indexes and a response excerpt with option letters and geometry. [HR-Bench](https://huggingface.co/datasets/DreamMr/HR-Bench) · [Upstream LICENSE](https://huggingface.co/datasets/DreamMr/HR-Bench/blob/main/LICENSE) |

Pinned revisions are in [the data code](../evidence_vl/data.py) and [the model settings](../evidence_vl/core.py).
