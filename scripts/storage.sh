#!/usr/bin/env bash
# Source this file from the project checkout.
export PROJECT_STORAGE="${PROJECT_STORAGE:-/root/autodl-tmp/qwen3-vl-image-qa}"
export HF_HOME="$PROJECT_STORAGE/cache/hf"
export HF_DATASETS_CACHE="$PROJECT_STORAGE/cache/datasets"
export HF_XET_CACHE="$PROJECT_STORAGE/cache/xet"
export TORCH_HOME="$PROJECT_STORAGE/cache/torch"
export XDG_CACHE_HOME="$PROJECT_STORAGE/cache/xdg"
export TRITON_CACHE_DIR="$PROJECT_STORAGE/cache/triton"
export VLLM_CACHE_ROOT="$PROJECT_STORAGE/cache/vllm"
export CONDA_PKGS_DIRS="$PROJECT_STORAGE/cache/conda"
export PIP_CACHE_DIR="$PROJECT_STORAGE/cache/pip"
export TMPDIR="$PROJECT_STORAGE/work"
mkdir -p "$TMPDIR" "$PROJECT_STORAGE/runs" "$PROJECT_STORAGE/data"
