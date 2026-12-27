#!/usr/bin/env bash
set -u
printf '== Time and OS ==\n'
date -Is
uname -srmo
cat /etc/os-release
printf '\n== GPU and processes ==\n'
nvidia-smi
command -v nvcc >/dev/null && nvcc --version
printf '\n== Storage ==\n'
df -h / /root/autodl-tmp
printf '\n== Conda and Python ==\n'
command -v python || true
conda_bin="${CONDA_BIN:-/root/miniconda3/bin/conda}"
python_bin="${PYTHON_BIN:-/root/miniconda3/bin/python}"
if [[ -x "$conda_bin" ]]; then
  "$conda_bin" --version
  "$conda_bin" env list
fi
if [[ -x "$python_bin" ]]; then
  "$python_bin" - <<'PY'
import importlib.metadata
import sys
print("Python", sys.version)
for name in ("torch", "torchvision", "transformers", "peft", "vllm"):
    try:
        print(name, importlib.metadata.version(name))
    except importlib.metadata.PackageNotFoundError:
        print(name, "absent")
try:
    import torch
    print("torch CUDA runtime", torch.version.cuda)
    print("torch.cuda.is_available()", torch.cuda.is_available())
    if torch.cuda.is_available():
        print(torch.cuda.get_device_properties(0))
        print("BF16", torch.cuda.is_bf16_supported())
        print("CUDA multiply", (torch.ones(2, device="cuda", dtype=torch.bfloat16) * 2).tolist())
except Exception as error:
    print("PyTorch CUDA check failed:", repr(error))
PY
fi
printf '\n== Public download endpoints ==\n'
for host in https://huggingface.co https://hf-mirror.com https://modelscope.cn; do
  curl -sSL --max-time 10 -o /dev/null \
    -w "$host %{http_code} %{time_total}s\n" \
    "$host" || true
done
for host in https://huggingface.co https://hf-mirror.com; do
  curl -sSL --range 0-1023 --max-time 12 --max-filesize 1048576 -o /dev/null \
    -w "$host model range %{http_code} %{size_download} bytes %{time_total}s\n" \
    "$host/Qwen/Qwen3-VL-2B-Instruct/resolve/89644892e4d85e24eaac8bacfd4f463576704203/model.safetensors" || true
done
