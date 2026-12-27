import argparse
import base64
import json
from collections import Counter, defaultdict
from pathlib import Path

from .core import MODELS, normalize_box, open_image, pixel_box, read_jsonl, resize, sha256, write_json

HRBENCH = "DreamMr/HR-Bench"
HR_REVISION = "83b9013d6293b85dc507e87199ca52517536939c"
VISCOT = "deepcs233/Visual-CoT"
VISCOT_REVISION = "223d2d8c1146fda2bb918801b8276c587b78b61c"


def fetch(repo, revision, filename):
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo, filename, revision=revision, repo_type="dataset"))


def save_rows(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def prepare_cache_workload(output, rows, count):
    groups = defaultdict(dict)
    for row in rows:
        groups[row["image_id"]][row["question"].casefold()] = row
    selected = [list(group.values()) for group in groups.values() if len(group) >= 2][:count]
    if len(selected) != count:
        raise ValueError(f"need {count} images with 2 distinct annotated questions; found {len(selected)}")
    cache_keys = {questions[0]["image_id"] for questions in selected}
    calibration = next(row for row in rows if row["image_id"] not in cache_keys)
    primer = "Describe the most prominent visible text in a few words."
    prime_rows = []
    for questions in selected:
        row = questions[0]
        assert primer.casefold() not in {q["question"].casefold() for q in questions}
        prime_rows.append({**row, "id": f"prime-{row['image_id']}", "question": primer, "answer": ""})
    save_rows(output / "cache-prime.jsonl", prime_rows)
    save_rows(output / "cache-measure.jsonl", [group[i] for i in (0, 1) for group in selected])
    save_rows(output / "cache-calibration.jsonl", [calibration])


def smoke(output):
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (384, 384), "white")
    ImageDraw.Draw(image).rectangle((120, 120, 263, 263), fill="red")
    path = output / "red-square.png"
    image.save(path)
    save_rows(output / "train.jsonl", [{
        "id": "synthetic-red-square", "image": path.name,
        "question": "What color is the square?", "answer": "red",
        "box": [312, 312, 688, 688],
    }])


def prepare_hrbench(output, count, seed, parquet):
    import pyarrow.parquet as pq

    parquet = parquet or fetch(HRBENCH, HR_REVISION, "hr_bench_4k.parquet")
    table = pq.ParquetFile(parquet)
    groups = defaultdict(list)
    index = 0
    for batch in table.iter_batches(columns=["index", "cycle_category", "category"]):
        for row in batch.to_pylist():
            if str(row["cycle_category"]) == "0":
                rank = sha256(f"{seed}:{row['index']}".encode())
                groups[row["category"]].append((rank, index))
            index += 1
    if not 0 < count <= sum(map(len, groups.values())):
        raise ValueError(f"invalid sample count {count}; found {dict((k, len(v)) for k, v in groups.items())}")
    for group in groups.values():
        group.sort(reverse=True)
    selected = []
    while len(selected) < count:
        for category in sorted(groups):
            if groups[category] and len(selected) < count:
                selected.append(groups[category].pop()[1])
    wanted = set(selected)
    images = output / "images"
    images.mkdir(exist_ok=True)
    rows = {}
    offset = 0
    for batch in table.iter_batches(batch_size=16):
        for position in sorted(wanted.intersection(range(offset, offset + len(batch)))):
            row = batch.slice(position - offset, 1).to_pylist()[0]
            data = base64.b64decode(row["image"], validate=True)
            digest = sha256(data)
            path = images / digest
            if not path.exists():
                path.write_bytes(data)
            answer = row["answer"].strip().upper()
            if answer not in {"A", "B", "C", "D"}:
                raise ValueError(f"unexpected answer key for {row['index']}: {answer}")
            rows[position] = {
                "id": str(row["index"]), "image": path.relative_to(output).as_posix(),
                "image_id": digest, "question": row["question"], "answer": answer,
                "category": row["category"], "cycle": 0,
                "choices": {key: row[key] for key in "ABCD"},
            }
        offset += len(batch)
        if len(rows) == count:
            break
    save_rows(output / "eval.jsonl", [rows[position] for position in selected])
    write_json(output / "subset.json", {
        "dataset": HRBENCH, "revision": HR_REVISION, "file": "hr_bench_4k.parquet",
        "seed": seed, "cycle": 0, "selection": "category round-robin after SHA256(seed:index) sort",
        "ids": [rows[position]["id"] for position in selected],
    })


def prepare_viscot(output, images, annotations, count, seed, holdout_from=(), cache_images=0):
    annotations = annotations or fetch(VISCOT, VISCOT_REVISION, "metadata/textvqa_cot_train.jsonl")
    excluded = [row for manifest in holdout_from for row in read_jsonl(manifest)]
    excluded_names = {Path(row["image"]).name for row in excluded}
    excluded_digests = {row["image_id"] for row in excluded}
    grouped = defaultdict(list)
    skips = Counter()
    dimensions = {}
    seen = set()
    for row in read_jsonl(annotations):
        try:
            name = row["image"]
            if Path(name).name != name:
                raise ValueError("unexpected image filename")
            if name in excluded_names:
                skips["excluded original image name"] += 1
                continue
            image_path = images / name
            if name not in dimensions:
                image = open_image(image_path)
                dimensions[name] = (image.size, resize(image, 384 * 384).size, sha256(image_path.read_bytes()))
            (width, height), resized, digest = dimensions[name]
            if digest in excluded_digests:
                skips["excluded original image SHA256"] += 1
                continue
            aw, ah = row["width"], row["height"]
            if abs(width * ah - height * aw) > width + height:
                raise ValueError("aspect ratio differs from annotation")
            boxes = row["bboxs"]
            if not boxes:
                raise ValueError("empty evidence")
            for box in boxes:
                normalize_box(box, aw, ah)
            union = [min(b[0] for b in boxes), min(b[1] for b in boxes),
                     max(b[2] for b in boxes), max(b[3] for b in boxes)]
            box = normalize_box(union, aw, ah)
            projected = pixel_box(box, resized)
            expected = [value * resized[i % 2] / (aw, ah)[i % 2] for i, value in enumerate(union)]
            if any(abs(a - b) > 1 + resized[i % 2] / 1000
                   for i, (a, b) in enumerate(zip(projected, expected))):
                raise ValueError("resized box does not align")
            question, answer = row["question"].strip(), row["answer"].strip()
            if not question or not answer:
                raise ValueError("empty question or answer")
        except (KeyError, TypeError, ValueError, OSError) as error:
            skips[type(error).__name__ + ": " + (str(error) if isinstance(error, ValueError) else "")] += 1
            continue
        uid = sha256(f"{digest}\0{question}\0{answer}".encode())[:24]
        if uid in seen:
            skips["duplicate question and answer"] += 1
            continue
        seen.add(uid)
        grouped[digest].append({
            "id": uid, "image_id": digest, "image": image_path.resolve().as_posix(),
            "question": question, "answer": answer, "box": box,
        })
    ranked = sorted(grouped, key=lambda key: sha256(f"{seed}:{key}".encode()))
    groups = ranked[:count]
    if holdout_from:
        if len(groups) != count:
            raise ValueError(f"requested {count} disjoint images; found {len(groups)}")
        assert excluded_digests.isdisjoint(groups)
        validation = [row for key in groups for row in grouped[key]]
        save_rows(output / "val.jsonl", validation)
        write_json(output / "viscot.json", {
            "dataset": VISCOT, "revision": VISCOT_REVISION, "source": "TextVQA",
            "selection": "SHA256(seed:image_sha256) sorted; all valid questions per selected image",
            "seed": seed, "validation_images": len(groups), "validation_questions": len(validation),
            "exclusion_manifests": [
                {"name": p.name, "sha256": sha256(p.read_bytes())} for p in holdout_from
            ],
            "excluded_original_names": len(excluded_names), "excluded_image_hashes": len(excluded_digests),
            "annotation_sha256": sha256(annotations.read_bytes()), "rejected": dict(skips),
            "validation_sha256": sha256((output / "val.jsonl").read_bytes()),
        })
        if cache_images:
            prepare_cache_workload(output, validation, cache_images)
        return
    if len(groups) < 2:
        raise ValueError(f"need 2+ valid image groups; found {len(groups)}; skips {dict(skips)}")
    validation = max(1, len(groups) // 10)
    splits = {}
    for name, keys in (("val", groups[:validation]), ("train", groups[validation:])):
        rows = [row for key in keys for row in grouped[key]]
        splits[name] = {"questions": len(rows), "images": len(keys)}
        save_rows(output / f"{name}.jsonl", rows)
    write_json(output / "viscot.json", {
        "dataset": VISCOT, "revision": VISCOT_REVISION, "source": "TextVQA",
        "units": "xyxy normalized 0-1000; union of annotated regions",
        "seed": seed, "splits": splits, "rejected": dict(skips),
        "annotation_sha256": sha256(annotations.read_bytes()),
    })


def main():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="dataset", required=True)
    for name in ("smoke", "hrbench", "viscot"):
        sub = subparsers.add_parser(name)
        sub.add_argument("--out", type=Path, required=True)
        if name != "smoke":
            sub.add_argument("--seed", type=int, default=17)
            sub.add_argument("--count", type=int, default=8 if name == "hrbench" else 512)
        if name == "hrbench":
            sub.add_argument("--parquet", type=Path)
        if name == "viscot":
            sub.add_argument("--images", type=Path, required=True)
            sub.add_argument("--annotations", type=Path)
            sub.add_argument("--holdout-from", nargs="+", type=Path, default=())
            sub.add_argument("--cache-images", type=int, default=0)
    model = subparsers.add_parser("model")
    model.add_argument("--size", choices=MODELS, required=True)
    args = parser.parse_args()
    if args.dataset == "model":
        from huggingface_hub import snapshot_download

        repo, revision = MODELS[args.size]
        print(snapshot_download(repo, revision=revision))
        return
    args.out.mkdir(parents=True, exist_ok=True)
    if args.dataset == "smoke":
        smoke(args.out)
    elif args.dataset == "hrbench":
        prepare_hrbench(args.out, args.count, args.seed, args.parquet)
    else:
        if args.cache_images < 0 or (args.cache_images and not args.holdout_from):
            parser.error("--cache-images requires --holdout-from and a positive image count")
        prepare_viscot(args.out, args.images, args.annotations, args.count, args.seed,
                       args.holdout_from, args.cache_images)


if __name__ == "__main__":
    main()
