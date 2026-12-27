#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/storage.sh

run_dir="${1:-$PROJECT_STORAGE/runs/hr4k-baseline}"
manifest="${2:-$PROJECT_STORAGE/data/hr4k-smoke/eval.jsonl}"
serve_env="${SERVE_ENV:-$PROJECT_STORAGE/envs/serve}"
port="${VLLM_PORT:-8000}"
[[ -r "$manifest" && -x "$serve_env/bin/vllm" ]]
mkdir "$run_dir"
export PATH="$serve_env/bin:$PATH" HF_HUB_OFFLINE=1
snapshot="$(python -m evidence_vl.data model --size 4b)"
bash scripts/serve.sh "$snapshot" > "$run_dir/server.txt" 2>&1 &
server=$!
trap 'kill "$server" 2>/dev/null || true; wait "$server" 2>/dev/null || true' EXIT
trap 'exit 130' INT TERM
ready=0
for ((attempt=0; attempt<120; ++attempt)); do
  if curl -fsS --max-time 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
    ready=1
    break
  fi
  if ! kill -0 "$server" 2>/dev/null; then
    break
  fi
  sleep 2
done
if [[ "$ready" != 1 ]]; then
  tail -n 30 "$run_dir/server.txt" >&2
  exit 1
fi
nvidia-smi > "$run_dir/nvidia-smi-ready.txt"
timeout --foreground --signal=INT --kill-after=30 8m python -m evidence_vl.evaluate \
  --manifest "$manifest" --out "$run_dir/evaluation" --strategies low high \
  --concurrency 1 --url "http://127.0.0.1:$port/v1" --timeout 60
python - "$run_dir/evaluation/summary.json" <<'PY'
import json
import sys
from pathlib import Path

summary = json.loads(Path(sys.argv[1]).read_text())
print(json.dumps(summary, indent=2))
if {row["strategy"] for row in summary} != {"low", "high"} or any(row["failures"] for row in summary):
    raise SystemExit("Baseline smoke had missing or failed requests")
PY
