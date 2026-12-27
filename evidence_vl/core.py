import hashlib
import json
import math
import re
from pathlib import Path

from PIL import Image, ImageOps

MODELS = {
    "2b": ("Qwen/Qwen3-VL-2B-Instruct", "89644892e4d85e24eaac8bacfd4f463576704203"),
    "4b": ("Qwen/Qwen3-VL-4B-Instruct", "ebb281ec70b05090aa6165b016eac8ec08e71b17"),
}
LOW_PIXELS = 384 * 384
HIGH_PIXELS = 2048 * 2048
BOX_PROMPT = (
    'Give the smallest region containing the evidence for the answer. '
    'Return JSON only: {"box":[x1,y1,x2,y2],"answer":"..."}. '
    'Use integer x/y coordinates on the full image normalized to 0–1000, '
    'with top-left (0,0) and bottom-right (1000,1000).'
)
ANSWER_PROMPT = "Answer with a short phrase only."
MCQ_PROMPT = "Answer with a single option letter (A, B, C or D)."


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def open_image(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def resize(image, pixels):
    width, height = image.size
    scale = min(1, math.sqrt(pixels / (width * height)))
    if scale == 1:
        return image
    size = (max(1, int(width * scale)), max(1, int(height * scale)))
    return image.resize(size, Image.Resampling.LANCZOS)


def valid_box(box):
    return (
        isinstance(box, (list, tuple))
        and len(box) == 4
        and all(type(value) is int and 0 <= value <= 1000 for value in box)
        and box[0] < box[2]
        and box[1] < box[3]
    )


def normalize_box(box, width, height):
    x1, y1, x2, y2 = box
    if not all(math.isfinite(value) for value in box):
        raise ValueError("non-finite coordinates")
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError("box outside annotation dimensions")
    return [
        math.floor(x1 / width * 1000), math.floor(y1 / height * 1000),
        math.ceil(x2 / width * 1000), math.ceil(y2 / height * 1000),
    ]


def pixel_box(box, size, pad=0):
    if not valid_box(box):
        raise ValueError("invalid normalized evidence box")
    x1, y1, x2, y2 = box
    width, height = size
    dx, dy = (x2 - x1) * pad, (y2 - y1) * pad
    return (
        max(0, math.floor((x1 - dx) * width / 1000)),
        max(0, math.floor((y1 - dy) * height / 1000)),
        min(width, math.ceil((x2 + dx) * width / 1000)),
        min(height, math.ceil((y2 + dy) * height / 1000)),
    )


def evidence(text):
    text = text.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    try:
        obj = json.loads(fenced[1] if fenced else text)
    except json.JSONDecodeError:
        return None, ""
    if not isinstance(obj, dict):
        return None, ""
    box, answer = obj.get("box"), obj.get("answer")
    return (box if valid_box(box) else None), (answer if isinstance(answer, str) else "")


def coordinate_token_positions(answer, prefix_length, offsets):
    match = re.match(r'\{"box":\[(\d+),(\d+),(\d+),(\d+)\],"answer":', answer)
    if match is None:
        raise ValueError("unexpected evidence target format")
    selected = set()
    for i in range(1, 5):
        left, right = (prefix_length + p for p in match.span(i))
        positions = {j for j, (start, end) in enumerate(offsets) if start < end and end > left and start < right}
        if not positions:
            raise ValueError("coordinate characters missing from token offsets")
        selected.update(positions)
    return sorted(selected)


def option_letter(text):
    match = re.fullmatch(r"\s*(?:answer\s*:\s*)?\(?([A-D])\)?[.!]?\s*", text, re.I)
    return match[1].upper() if match else None


def question_text(row):
    if "choices" not in row:
        return row["question"]
    choices = "\n".join(f"{key}. {row['choices'][key]}" for key in "ABCD")
    return f"{row['question']}\n{choices}"


def box_iou(a, b):
    if a is None:
        return 0.0
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    a_area = (a[2] - a[0]) * (a[3] - a[1])
    b_area = (b[2] - b[0]) * (b[3] - b[1])
    return intersection / (a_area + b_area - intersection)
