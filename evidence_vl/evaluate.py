import argparse
import concurrent.futures
import json
import math
import random
import statistics
import subprocess
import threading
import time
from collections import defaultdict
from pathlib import Path

from .core import HIGH_PIXELS, LOW_PIXELS, box_iou, open_image, option_letter, read_jsonl, sha256, write_json
from .infer import STRATEGIES, Client, ms, predict


def measurements(rows, wall_seconds, gpu_peak_mib):
    failure_count = sum("error" in row for row in rows)
    good = [row for row in rows if "error" not in row]
    result = {
        "n": len(rows), "failures": failure_count, "failure_rate": failure_count / len(rows),
        "accuracy": sum(row.get("correct", False) for row in rows) / len(rows),
        "crop_rate": sum(row.get("crop", False) for row in rows) / len(rows),
        "successful_questions_per_second": len(good) / wall_seconds,
        "completion_tokens_per_second": sum(
            call["usage"].get("completion_tokens", 0) for row in good for call in row["calls"]
        ) / wall_seconds,
        "wall_seconds": wall_seconds, "gpu_device_peak_sampled_mib": gpu_peak_mib,
    }
    for key in ("e2e_ms", "first_stage_ttft_ms", "final_stage_ttft_ms"):
        values = sorted(row[key] for row in good)
        result[f"{key}_p50"] = statistics.median(values) if values else None
        result[f"{key}_p95"] = values[math.ceil(0.95 * len(values)) - 1] if values else None
    if rows[0]["has_gold_box"] and rows[0]["strategy"] in {"evidence", "always", "adaptive"}:
        result.update(
            valid_box_rate=sum(row.get("box") is not None for row in rows) / len(rows),
            mean_iou=sum(row.get("iou", 0) for row in rows) / len(rows),
            iou_at_50=sum(row.get("iou", 0) >= 0.5 for row in rows) / len(rows),
        )
    return result


class MemorySampler:
    def __init__(self, index):
        self.index = str(index)
        self.stop = threading.Event()
        self.values = []
        self.worker = threading.Thread(target=self.poll, daemon=True)

    def poll(self):
        while not self.stop.is_set():
            try:
                result = subprocess.check_output(
                    ["nvidia-smi", "-i", self.index, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    text=True, stderr=subprocess.DEVNULL, timeout=3,
                )
                self.values.append(int(result.strip()))
            except (OSError, ValueError, subprocess.SubprocessError):
                return
            self.stop.wait(0.1)


def select_workload(rows, workload, limit):
    groups = defaultdict(list)
    for row in rows:
        groups[row["image_id"]].append(row)
    if workload == "different":
        selected = [group[0] for group in groups.values()]
    else:
        distinct = [list({row["question"]: row for row in group}.values()) for group in groups.values()]
        selected = max(distinct, key=len)
        if len(selected) >= 2:
            return [selected[i % len(selected)] for i in range(limit)]
    if len(selected) < limit:
        raise ValueError(f"{workload} requires {limit} distinct requests, only {len(selected)} available")
    return selected[:limit]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="qwen4b")
    parser.add_argument("--strategies", nargs="+", choices=STRATEGIES, default=["low", "high"])
    parser.add_argument("--concurrency", nargs="+", type=int, choices=(1, 2, 4, 8), default=[1])
    parser.add_argument("--workload", choices=("evaluation", "different", "same"), default="evaluation")
    parser.add_argument("--requests", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--area-limit", type=float, default=0.25)
    parser.add_argument("--pad", type=float, default=0.15)
    parser.add_argument("--max-tokens", type=int, default=96)
    parser.add_argument("--timeout", type=float, default=90)
    parser.add_argument("--gpu-index", type=int, default=0)
    args = parser.parse_args()
    rows = read_jsonl(args.manifest)
    if not rows or not (0 <= args.area_limit <= 1) or args.pad < 0 or args.requests < 1 or args.warmup < 0:
        raise ValueError("invalid evaluation configuration")
    if "oracle" in args.strategies and any("box" not in row for row in rows):
        raise ValueError("oracle requires annotated evidence boxes")
    if args.workload != "evaluation":
        rows = select_workload(rows, args.workload, args.requests)
    if max(args.concurrency) > len(rows):
        raise ValueError("each load condition needs at least as many requests as concurrent workers")
    if len(set(args.strategies)) != len(args.strategies) or len(set(args.concurrency)) != len(args.concurrency):
        raise ValueError("duplicate strategy or concurrency")
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "config.json", {
        **{name: str(value) if isinstance(value, Path) else value for name, value in vars(args).items()},
        "manifest_sha256": sha256(args.manifest.read_bytes()), "ids": [row["id"] for row in rows],
        "low_pixels": LOW_PIXELS, "high_pixels": HIGH_PIXELS,
        "temperature": 0, "seed": 17, "latency": "worker start through decode, preprocessing, HTTP and final answer",
    })
    client = Client(args.url, args.model, args.timeout)

    def run(row, strategy, concurrency):
        started = time.perf_counter()
        result = {
            "id": row["id"], "category": row.get("category"), "strategy": strategy,
            "concurrency": concurrency, "gold": row["answer"], "has_gold_box": "box" in row,
        }
        try:
            image = open_image(args.manifest.parent / row["image"])
            result.update(predict(
                client, image, row, strategy, args.area_limit, args.pad, args.max_tokens, started,
            ))
            if "choices" in row:
                result["scored_answer"] = option_letter(result["answer"])
                result["correct"] = result["scored_answer"] == row["answer"]
            else:
                normalize = lambda value: " ".join(value.casefold().split())
                result["correct"] = normalize(result["answer"]) == normalize(row["answer"])
            if "box" in row and strategy in {"evidence", "always", "adaptive"}:
                result["gold_box"] = row["box"]
                result["iou"] = box_iou(result["box"], row["box"])
        except Exception as error:
            result["error"] = f"{type(error).__name__}: {error}"
            result["e2e_ms"] = ms(started)
        return result

    combinations = [(strategy, concurrency) for concurrency in args.concurrency for strategy in args.strategies]
    random.Random(17).shuffle(combinations)
    summary = []
    with (args.out / "predictions.jsonl").open("w", encoding="utf-8") as stream, (
        args.out / "warmup.jsonl"
    ).open("w", encoding="utf-8") as warmup:
        for strategy, concurrency in combinations:
            with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
                warmup_rows = [rows[i % len(rows)] for i in range(args.warmup * concurrency)]
                for result in pool.map(lambda row: run(row, strategy, concurrency), warmup_rows):
                    warmup.write(json.dumps(result, ensure_ascii=False) + "\n")
                warmup.flush()
                sampler = MemorySampler(args.gpu_index)
                sampler.worker.start()
                started = time.perf_counter()
                pending = [pool.submit(run, row, strategy, concurrency) for row in rows]
                measured = []
                try:
                    for task in concurrent.futures.as_completed(pending):
                        result = task.result()
                        measured.append(result)
                        stream.write(json.dumps(result, ensure_ascii=False) + "\n")
                        stream.flush()
                finally:
                    elapsed = time.perf_counter() - started
                    sampler.stop.set()
                    sampler.worker.join()
            summary.append({
                "strategy": strategy, "concurrency": concurrency, "workload": args.workload,
                **measurements(measured, elapsed, max(sampler.values, default=None)),
            })
            write_json(args.out / "summary.json", summary)
    if not any(row["failures"] < row["n"] for row in summary):
        raise SystemExit("All measured requests failed; inspect predictions.jsonl")


if __name__ == "__main__":
    main()
