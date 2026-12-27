#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/storage.sh
args=(
  --served-model-name qwen4b --host 127.0.0.1 --port "${VLLM_PORT:-8000}"
  --dtype bfloat16 --max-model-len 8192 --max-num-seqs 8
  --gpu-memory-utilization 0.85
  --limit-mm-per-prompt '{"image":1,"video":0}'
  --mm-processor-kwargs '{"size":{"shortest_edge":4096,"longest_edge":4194304}}'
  --generation-config vllm --mm-processor-cache-gb 0
)
case "${VLLM_PREFIX_CACHE:-off}" in
  off) args+=(--no-enable-prefix-caching) ;;
  on) args+=(--enable-prefix-caching) ;;
  *) printf 'VLLM_PREFIX_CACHE must be on or off\n' >&2; exit 2 ;;
esac
if [[ $# -gt 1 ]]; then
  printf 'usage: %s [merged-model-directory]\n' "$0" >&2
  exit 2
elif [[ $# -eq 1 ]]; then
  model="$1"
else
  model=Qwen/Qwen3-VL-4B-Instruct
  args+=(--revision ebb281ec70b05090aa6165b016eac8ec08e71b17)
fi
printf 'vllm serve %q ' "$model"
printf '%q ' "${args[@]}"
printf '\n'
exec vllm serve "$model" "${args[@]}"
