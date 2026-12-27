"""Controlled vLLM prefix-cache comparison on distinct questions per image."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import re
import statistics
import time
from urllib.request import Request, urlopen

from .core import open_image, read_jsonl, sha256, write_json
from .evaluate import measurements
from .infer import Client, ms, predict

COUNTERS = (
    "prefix_cache_queries", "prefix_cache_hits", "mm_cache_queries", "mm_cache_hits",
)


def read_counters(server):
    with urlopen(server + "/metrics", timeout=5) as response:
        payload = response.read().decode()
    result = {}
    for key in COUNTERS:
        values = re.findall(
            rf"^vllm:{key}_total(?:\{{[^\n]*\}})?\s+([^\s]+)", payload, re.MULTILINE,
        )
        if not values:
            raise RuntimeError(f"missing vLLM counter {key}")
        result[key] = int(sum(map(float, values)))
    return result


def reset_prefix_cache(server):
    with urlopen(Request(server + "/reset_prefix_cache", method="POST"), timeout=8):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--url", required=True, help="vLLM server base URL without /v1")
    parser.add_argument("--cache", choices=("off", "on"), required=True)
    parser.add_argument("--replicates", type=int, default=3)
    parser.add_argument("--concurrency", type=int, default=4)
    args = parser.parse_args()
    server = args.url.rstrip("/")
    files = {name: args.workload / f"cache-{name}.jsonl" for name in ("prime", "measure", "calibration")}
    prime, measured, calibration = (read_jsonl(files[name]) for name in files)
    images = [row["image_id"] for row in prime]
    group = len(images)
    assert args.replicates > 0 and args.concurrency > 0 and group % args.concurrency == 0
    assert len(set(images)) == group and len(measured) == 2 * group
    assert [row["image_id"] for row in measured] == images * 2
    assert len({(r["image_id"], r["question"].casefold()) for r in prime + measured}) == 3 * group
    assert {r["image_id"] for r in calibration}.isdisjoint(images)

    client = Client(server + "/v1", "qwen4b")
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "config.json", {
        "cache": args.cache, "mm_processor_cache_gb": 0, "concurrency": args.concurrency,
        "replicates": args.replicates, "images": group, "strategy": "high", "max_tokens": 96,
        "manifest_sha256": {name: sha256(path.read_bytes()) for name, path in files.items()},
        "measured_request_ids": [row["id"] for row in measured],
        "priming_request_ids": [row["id"] for row in prime],
        "order": "fixed batches; cold resets before each wave; warm primes with separate questions",
    })

    def run(row):
        started = time.perf_counter()
        result = {"id": row["id"], "image_id": row["image_id"], "strategy": "high", "has_gold_box": False}
        try:
            image = open_image(args.workload / row["image"])
            result.update(predict(client, image, row, "high", started=started))
            result["correct"] = result["answer"].strip().casefold() == row["answer"].strip().casefold()
        except Exception as error:
            result.update(error=f"{type(error).__name__}: {error}", e2e_ms=ms(started))
        return result

    def waves(pool, rows):
        results = []
        for i in range(0, len(rows), args.concurrency):
            results.extend(pool.map(run, rows[i:i + args.concurrency]))
        return results

    successful = True
    summary = []
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool, (
        args.out / "predictions.jsonl"
    ).open("w", encoding="utf-8") as stream:
        if any("error" in row for row in waves(pool, calibration * args.concurrency)):
            raise RuntimeError("unrelated service warmup failed")
        for number in range(1, args.replicates + 1):
            phases = ("cold", "warm") if number % 2 else ("warm", "cold")
            for phase in phases:
                reset_prefix_cache(server)
                if phase == "warm" and any("error" in row for row in waves(pool, prime)):
                    raise RuntimeError("cache priming failed")
                traces, duration = [], 0.0
                initial = read_counters(server)
                for offset in (0, group):
                    if phase == "cold":
                        reset_prefix_cache(server)
                    began = time.perf_counter()
                    part = waves(pool, measured[offset:offset + group])
                    duration += time.perf_counter() - began
                    traces.extend(part)
                final = read_counters(server)
                for row in traces:
                    stream.write(json.dumps({
                        "phase": phase, "replicate": number, "cache": args.cache, **row,
                    }, ensure_ascii=False) + "\n")
                stream.flush()
                record = measurements(traces, duration, None)
                api = sorted(row["calls"][0]["api_ttft_ms"] for row in traces if "error" not in row)
                record.update({
                    "phase": phase, "replicate": number, "cache": args.cache,
                    "api_ttft_p50_ms": statistics.median(api) if api else None,
                    "api_ttft_p95_ms": api[math.ceil(0.95 * len(api)) - 1] if api else None,
                    **{key: final[key] - initial[key] for key in COUNTERS},
                })
                summary.append(record)
                successful &= record["failures"] == 0
                write_json(args.out / "summary.json", summary)
                print(json.dumps(record), flush=True)
    if not successful:
        raise SystemExit("one or more measured requests failed")


if __name__ == "__main__":
    main()
