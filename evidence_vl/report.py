import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

from .core import read_jsonl, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    series = {run: json.loads((run / "summary.json").read_text(encoding="utf-8")) for run in args.runs}
    figure, axis = plt.subplots(figsize=(8, 5), layout="constrained")
    plotted = False
    for run, rows in series.items():
        for row in rows:
            if row["workload"] != "evaluation" or row["concurrency"] != 1 or row["e2e_ms_p95"] is None:
                continue
            x, y = row["e2e_ms_p95"], row["accuracy"] * 100
            axis.scatter(x, y, label=f"{run.name} / {row['strategy']} (n={row['n']})")
            plotted = True
    if plotted:
        axis.set(xlabel="End-to-end p95 (ms)", ylabel="Accuracy (%)", ylim=(-3, 103))
        axis.legend()
        axis.grid(alpha=0.25)
        figure.savefig(args.out / "accuracy-p95.png", dpi=160)
    plt.close(figure)
    figure, axis = plt.subplots(figsize=(8, 5), layout="constrained")
    plotted = False
    for run, rows in series.items():
        for strategy in sorted({row["strategy"] for row in rows}):
            points = sorted((row for row in rows if row["strategy"] == strategy and row["workload"] != "evaluation"),
                            key=lambda row: row["concurrency"])
            if points:
                axis.plot([p["concurrency"] for p in points], [p["successful_questions_per_second"] for p in points],
                          marker="o", label=f"{run.name} / {points[0]['workload']} / {strategy}")
                plotted = True
    if plotted:
        axis.set(xlabel="Concurrent workers", ylabel="Successful questions per second", xticks=[1, 2, 4, 8])
        axis.legend()
        axis.grid(alpha=0.25)
        figure.savefig(args.out / "throughput-concurrency.png", dpi=160)
    plt.close(figure)
    failures = []
    for run in args.runs:
        rows = read_jsonl(run / "predictions.jsonl")
        # Keep each distinct observed failure type per strategy with a trace for review.
        seen = set()
        for row in sorted(rows, key=lambda row: (row["strategy"], row["concurrency"], str(row["id"]))):
            if row.get("correct"):
                continue
            if "error" in row:
                kind = row["error"].split(":", 1)[0]
            elif row.get("routing_reason", "").startswith("invalid_box"):
                kind = "invalid_box"
            elif "iou" in row:
                kind = "iou_below_0.5" if row["iou"] < 0.5 else "wrong_answer_with_iou_at_least_0.5"
            else:
                kind = "wrong_answer"
            key = (row["strategy"], kind)
            if key not in seen:
                seen.add(key)
                failures.append({"run": run.name, "kind": kind, **row})
    write_json(args.out / "failure-cases.json", failures)


if __name__ == "__main__":
    main()
