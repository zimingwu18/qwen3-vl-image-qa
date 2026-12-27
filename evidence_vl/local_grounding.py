"""Evaluate localization using a local Transformers model and optional PEFT adapter."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from .core import ANSWER_PROMPT, BOX_PROMPT, HIGH_PIXELS, LOW_PIXELS, box_iou, evidence
from .core import open_image, read_jsonl, resize, sha256, write_json, pixel_box


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--crop-pad", type=float, nargs="+", default=[])
    args = parser.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 required; run a GPU smoke test first")
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
        device_map={"": 0},
    )
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter, local_files_only=True)
    model.eval()
    rows = read_jsonl(args.manifest)
    if args.limit is not None:
        rows = rows[:args.limit]
    if not rows:
        raise ValueError("empty evaluation set")

    def generate(image, prompt, budget):
        messages = [{"role": "user", "content": [
            {"type": "image", "image": resize(image, budget)},
            {"type": "text", "text": prompt},
        ]}]
        inputs = processor.apply_chat_template(
            messages, tokenize=True, return_dict=True, return_tensors="pt", add_generation_prompt=True,
        ).to("cuda")
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=96, do_sample=False)
        return processor.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    def normalize(text):
        return " ".join(text.casefold().split())

    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "config.json", {
        "dataset_sha256": sha256(args.manifest.read_bytes()),
        "ids": [row["id"] for row in rows], "crop_pads": args.crop_pad,
        "model": str(args.model), "adapter": str(args.adapter) if args.adapter else None,
        "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "max_new_tokens": 96,
    })
    results = []
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    with (args.out / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            image = open_image(args.manifest.parent / row["image"])
            raw = generate(image, row["question"] + "\n" + BOX_PROMPT, LOW_PIXELS)
            box, answer = evidence(raw)
            result = {
                "id": row["id"], "image_id": row["image_id"], "box": box, "iou": box_iou(box, row["box"]),
                "correct": normalize(answer) == normalize(row["answer"]), "raw": raw,
            }
            if args.crop_pad:
                result["crop_correct"] = {}
                result["crop_answers"] = {}
                for pad in args.crop_pad:
                    crop = image.crop(pixel_box(box, image.size, pad)) if box is not None else image
                    cropped_answer = generate(crop, row["question"] + "\n" + ANSWER_PROMPT, HIGH_PIXELS)
                    result["crop_correct"][str(pad)] = normalize(cropped_answer) == normalize(row["answer"])
                    result["crop_answers"][str(pad)] = cropped_answer
            results.append(result)
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            stream.flush()
    write_json(args.out / "summary.json", {
        "n": len(results), "mean_iou": sum(r["iou"] for r in results) / len(results),
        "evaluation_seconds": perf_counter() - start,
        "iou_at_50": sum(r["iou"] >= 0.5 for r in results) / len(results),
        "valid_box_rate": sum(r["box"] is not None for r in results) / len(results),
        "exact_answer": sum(r["correct"] for r in results) / len(results),
        "crop_accuracy": {str(pad): sum(r["crop_correct"][str(pad)] for r in results) / len(results)
                          for pad in args.crop_pad},
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
    })


if __name__ == "__main__":
    main()
