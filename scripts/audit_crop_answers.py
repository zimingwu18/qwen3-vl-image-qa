"""Re-score archived multiple choice responses with an exact option-text check."""

import argparse
import re
from collections import Counter
from pathlib import Path

from evidence_vl.core import option_letter, read_jsonl, sha256, write_json


def normalize(text):
    return " ".join(text.casefold().split())


def option_with_text(text, choices):
    letter = option_letter(text)
    if letter is not None:
        return letter
    match = re.fullmatch(r"\s*(?:answer\s*:\s*)?([A-D])\s*[.):：-]\s*(\S[\s\S]*?)\s*", text, re.I)
    if match:
        letter = match[1].upper()
        if normalize(match[2]) == normalize(choices[letter]):
            return letter
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest = {row["id"]: row for row in read_jsonl(args.manifest)}
    groups = {}
    eligible = ("low", "high", "always", "adaptive")
    for row in read_jsonl(args.predictions):
        strategy = row["strategy"]
        if strategy not in eligible:
            continue
        group = groups.setdefault(strategy, {})
        uid = row["id"]
        if uid in group:
            raise ValueError(f"duplicate assessment for {strategy} and {uid}")
        row["alternate_correct"] = option_with_text(row["answer"], manifest[uid]["choices"]) == manifest[uid]["answer"]
        group[uid] = row
    for strategy in eligible:
        if groups[strategy].keys() != manifest.keys():
            raise ValueError(f"assessment coverage mismatch for {strategy}")

    def flips(key):
        high, adv = groups["high"], groups["adaptive"]
        counts = Counter((high[uid][key], adv[uid][key]) for uid in manifest)
        return {"right_to_wrong": counts[True, False], "wrong_to_right": counts[False, True]}

    write_json(args.out, {
        "manifest_sha256": sha256(args.manifest.read_bytes()),
        "predictions_sha256": sha256(args.predictions.read_bytes()),
        "n": len(manifest),
        "gold_option_counts": dict(Counter(row["answer"] for row in manifest.values())),
        "option_cycle_counts": dict(Counter(row["cycle"] for row in manifest.values())),
        "strategies": {
            strategy: {
                "original_correct": sum(row["correct"] for row in group.values()),
                "alternate_correct": sum(row["alternate_correct"] for row in group.values()),
                "recovered_ids": sorted(uid for uid, row in group.items()
                                        if not row["correct"] and row["alternate_correct"]),
            }
            for strategy, group in groups.items()
        },
        "high_to_adaptive": {"original": flips("correct"), "alternate": flips("alternate_correct")},
    })


if __name__ == "__main__":
    main()
