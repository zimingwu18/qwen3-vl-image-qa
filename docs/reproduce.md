# Reproduce the experiments

Use the [CPU quick start](../README.en.md#quick-start) for source-package acceptance. The GPU path uses Linux, Python 3.11 and a BF16-capable NVIDIA GPU. The 4B vLLM config targets the RTX 4090 D-class setup. Keep training and serving in separate environments. [vLLM 0.11.2 installation](https://docs.vllm.ai/en/v0.11.2/getting_started/installation/gpu/)

## Training and adapter reload

```bash
export PROJECT_STORAGE="$PWD/work"
source scripts/storage.sh
python3.11 -m venv .venv-train
.venv-train/bin/python -m pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cu128
.venv-train/bin/python -m pip install -r requirements-train.txt
.venv-train/bin/python -m pip check
train=.venv-train/bin/python
"$train" -m evidence_vl.data smoke --out "$PROJECT_STORAGE/data/smoke"
"$train" -m evidence_vl.train --model 2b --mode evidence --steps 1 --smoke \
  --manifest "$PROJECT_STORAGE/data/smoke/train.jsonl" --out "$PROJECT_STORAGE/runs/2b-smoke"
```

For the 2B ablation, set `TEXTVQA_IMAGES` to the directory of unpacked official image files. The preparation command attaches Visual CoT annotations and splits by image.

```bash
"$train" -m evidence_vl.data viscot --images "$TEXTVQA_IMAGES" --count 256 --seed 17 \
  --out "$PROJECT_STORAGE/data/viscot"
for weight in 0 1; do
  "$train" -m evidence_vl.train --model 2b --mode evidence --box-loss-weight "$weight" \
    --steps 120 --accumulation 2 --save-steps 20 --seed 17 \
    --manifest "$PROJECT_STORAGE/data/viscot/train.jsonl" \
    --out "$PROJECT_STORAGE/runs/2b-coordinate-$weight"
done
```

To resume, keep the same manifest, objective and total `--steps`, and pass `--resume` with a complete checkpoint. The original 4B comparison uses `--model 4b`, one job with `--mode answer` and one with `--mode evidence`. Omit `--box-loss-weight` for that comparison. Use the stated conditions in the [public experiment summary](../results/README.md) when comparing published results.

## Live inference and evaluation

```bash
export PROJECT_STORAGE="$PWD/work"
source scripts/storage.sh
python3.11 -m venv .venv-serve
source .venv-serve/bin/activate
python -m pip install -r requirements-serve.txt --extra-index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-report.txt
python -m pip check
bash scripts/serve.sh
```

From a second terminal in the source root, activate the same environment and point it at the same storage directory.

```bash
export PROJECT_STORAGE="$PWD/work"
source scripts/storage.sh
source .venv-serve/bin/activate
python -m evidence_vl.data hrbench --count 8 --seed 17 --out "$PROJECT_STORAGE/data/hr4k-smoke"
python -m evidence_vl.evaluate --manifest "$PROJECT_STORAGE/data/hr4k-smoke/eval.jsonl" \
  --out "$PROJECT_STORAGE/runs/hr4k-smoke" --strategies low high always adaptive --concurrency 1
python -m evidence_vl.demo
```

The UI listens at `http://127.0.0.1:7860`. Upload an authorized image and ask a question. Evaluation writes a config, predictions, warmup records and a summary. To serve a tuned adapter, first use `python -m evidence_vl.train --model 4b --merge-adapter PATH --out DIRECTORY` in the training environment, then restart the service with that directory as the argument to `scripts/serve.sh`.

Use `--workload different` or `same` with `--requests 24 --concurrency 1 2 4 8` for load tests. For GQA transfer, use the evaluation conditions in the [local study metrics](../results/local-5070/metrics.json), then evaluate each model on the same manifest via [the grounding CLI](../evidence_vl/local_grounding.py). [Serving results](../results/full-eval/README.md) · [Cache protocol](../results/followup/README.md)

## Capture the README demo

With the training environment active, run the following for a real 2B model run. The script draws the nameplate image, warms up once and then records a measured request through the project's adaptive router. The recorded timings include local image preparation and generation. The model completion path uses synchronous Transformers generation.

```bash
.venv-train/bin/python -m examples.capture_demo --out runs/capture-demo
```

The published [input](../examples/demo-input.png) and [capture](../examples/demo-capture.json) are the paired outputs of one RTX 5070 run. To rebuild the figures from that run and the published benchmark JSON, use an environment with Pillow and point the renderer at a local copy of the [Noto Sans SC variable font](https://github.com/google/fonts/tree/main/ofl/notosanssc).

```bash
python -m scripts.render_readme_assets --font "/path/to/NotoSansSC[wght].ttf"
```
