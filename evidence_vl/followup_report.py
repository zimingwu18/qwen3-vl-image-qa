"""Summarize the paired localization holdout and cache experiment."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
import statistics

from .core import read_jsonl, sha256, write_json


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def stage_folder(run, stage):
    name = Path((run / f"{stage}.done").read_text(encoding="utf-8").strip()).name
    return run / name / "evaluation"


def percentile(values, fraction):
    ordered = sorted(values)
    return ordered[max(0, math.ceil(fraction * len(ordered)) - 1)]


def paired_iou(reference, evidence, image_by_question):
    groups = defaultdict(list)
    deltas = {}
    for uid, image in image_by_question.items():
        deltas[uid] = evidence[uid].get("iou", 0.0) - reference[uid].get("iou", 0.0)
        groups[image].append(deltas[uid])
    clusters = [(len(group), sum(group)) for group in groups.values()]
    rng = random.Random(17)
    estimates = []
    for _ in range(10000):
        counts, totals = zip(*rng.choices(clusters, k=len(clusters)))
        estimates.append(sum(totals) / sum(counts))
    return {
        "delta": statistics.mean(deltas.values()),
        "image_cluster_bootstrap_ci95": [percentile(estimates, p) for p in (0.025, 0.975)],
        "improved": sum(x > 1e-12 for x in deltas.values()),
        "unchanged": sum(abs(x) <= 1e-12 for x in deltas.values()),
        "worsened": sum(x < -1e-12 for x in deltas.values()),
    }


def localization(run, workload):
    manifest = workload / "val.jsonl"
    audit = load(workload / "viscot.json")
    rows = read_jsonl(manifest)
    ids = [row["id"] for row in rows]
    image_by_question = {row["id"]: row["image_id"] for row in rows}
    assert len(image_by_question) == len(rows)
    assert audit["validation_sha256"] == sha256(manifest.read_bytes())
    datasets = {}
    model_summary = {}
    for model in ("base", "answer", "evidence"):
        stage = stage_folder(run, f"locate-{model}")
        config = load(stage / "config.json")
        records = read_jsonl(stage / "predictions.jsonl")
        assert config["ids"] == ids and config["manifest_sha256"] == audit["validation_sha256"]
        by_strategy = defaultdict(dict)
        for row in records:
            by_strategy[row["strategy"]][row["id"]] = row
        for label in ("evidence", "always", "oracle"):
            assert len(by_strategy[label]) == len(ids) and set(by_strategy[label]) == set(ids)
        datasets[model] = by_strategy
        model_summary[model] = load(stage / "summary.json")
    selected = datasets["evidence"]
    area_groups = defaultdict(list)
    for row in rows:
        x1, y1, x2, y2 = row["box"]
        area = (x2 - x1) * (y2 - y1) / 1_000_000
        band = "<1%" if area < 0.01 else ("1%-5%" if area < 0.05 else ">=5%")
        area_groups[band].append(row["id"])
    return {
        "audit": audit, "metrics": model_summary,
        "iou_evidence_minus_base": paired_iou(datasets["base"]["evidence"], selected["evidence"], image_by_question),
        "iou_evidence_minus_answer": paired_iou(
            datasets["answer"]["evidence"], selected["evidence"], image_by_question,
        ),
        "evidence_oracle_corrections": sum(
            selected["oracle"][uid].get("correct", False) and not selected["always"][uid].get("correct", False)
            for uid in ids
        ),
        "evidence_oracle_regressions": sum(
            selected["always"][uid].get("correct", False) and not selected["oracle"][uid].get("correct", False)
            for uid in ids
        ),
        "by_gold_box_area": {
            band: {"n": len(uids), **{
                model: statistics.mean(data["evidence"][uid].get("iou", 0.0) for uid in uids)
                for model, data in datasets.items()
            }}
            for band, uids in area_groups.items()
        },
    }


def cache(run):
    results = {}
    controls = ("measured_request_ids", "priming_request_ids", "manifest_sha256",
                "mm_processor_cache_gb", "concurrency", "images", "strategy", "max_tokens")
    previous = None
    for mode in ("off", "on"):
        stage = stage_folder(run, f"cache-{mode}")
        config = load(stage / "config.json")
        signature = {key: config[key] for key in controls}
        assert previous is None or signature == previous
        previous = signature
        summary = load(stage / "summary.json")
        rows = read_jsonl(stage / "predictions.jsonl")
        results[mode] = {}
        for phase in ("cold", "warm"):
            selected = [row for row in rows if row["phase"] == phase]
            groups = [row for row in summary if row["phase"] == phase]
            assert len(selected) == sum(group["n"] for group in groups)
            for number in range(1, config["replicates"] + 1):
                assert [r["id"] for r in selected if r["replicate"] == number] == config["measured_request_ids"]
            ok = [row for row in selected if "error" not in row]
            ttft = [row["calls"][0]["api_ttft_ms"] for row in ok]
            queries = sum(row["prefix_cache_queries"] for row in groups)
            hits = sum(row["prefix_cache_hits"] for row in groups)
            results[mode][phase] = {
                "n": len(selected), "failures": len(selected) - len(ok),
                "api_ttft_p50_ms": statistics.median(ttft), "api_ttft_p95_ms": percentile(ttft, 0.95),
                "end_to_end_p95_ms": percentile([row["e2e_ms"] for row in ok], 0.95),
                "questions_per_second": len(ok) / sum(row["wall_seconds"] for row in groups),
                "prefix_cache_queries": queries, "prefix_cache_hits": hits,
                "prefix_cache_hit_rate": hits / queries if queries else None,
                "replicates": groups,
            }
    return {"fixed_controls": previous, "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.out / "metrics.json", {
        "localization": localization(args.run, args.workload), "cache": cache(args.run),
    })


if __name__ == "__main__":
    main()
