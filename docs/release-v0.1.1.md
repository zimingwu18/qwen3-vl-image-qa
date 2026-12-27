# v0.1.1 · Qwen3-VL Image QA: Evidence Localization and Adaptive Cropping

Documentation and packaging update making English the default repository homepage with a top badge switch to Simplified Chinese (`README.zh-CN.md`).

- Set English as the primary `README.md` with a one-click language badge linking to `README.zh-CN.md` (and back to `README.md` from the Chinese page).
- Standardized all `results/` summary subpages (`results/README.md`, `local-5070`, `full-eval`, `followup`) to English with matching English figures, while keeping the full Chinese README and Chinese figures intact.
- Updated repository metadata and `docs/reproduce.md` links to match the English-first layout.
- No changes to model code, benchmarks, replay fixtures, or regression tests.

## Install and run the first example

Download and extract `qwen3-vl-image-qa-v0.1.1.zip`. Enter the extracted project directory with Python 3.11.

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-common.txt
.venv/bin/python -m examples.replay
```

On Windows PowerShell use `python -m venv .venv` and `.venv/Scripts/python.exe` for the next two commands. Expect `Replay OK: answer=A, crop=true, route=small_box, calls=2` and `runs/replay.json`.

## 中文摘要

本版本将仓库默认首页切换为英文版 `README.md`，并在顶部提供徽章按钮一键切换至简体中文版 `README.zh-CN.md`；同时将 `results/` 下的 4 个实验摘要子页面与仓库 About 简介统一为英文。代码、评测结果与 CPU 回放用例均无改动。
