"""Capture a real Qwen3-VL route on a redistributable, project-drawn test image."""

import argparse
from pathlib import Path
from time import perf_counter

from PIL import Image, ImageDraw, ImageFont

from evidence_vl.core import MODELS, resize, sha256, write_json
from evidence_vl.infer import ms, predict

QUESTION = "What serial number is printed on the NODE C07 nameplate? Return the serial number only."
GOLD = "VX-4827"


def test_image():
    image = Image.new("RGB", (1440, 960), "#e8eef0")
    draw = ImageDraw.Draw(image)

    def text(pos, value, size, color):
        draw.text(pos, value, fill=color, font=ImageFont.load_default(size))

    draw.rectangle((0, 0, 1440, 194), fill="#112631")
    text((72, 46), "EDGE COMPUTE / INVENTORY", 49, "#ffffff")
    text((74, 121), "RACK 03    /    MAINTENANCE PANEL", 27, "#a5c4c7")
    for index, (node, serial) in enumerate((("A02", "QR-1953"), ("B14", "JD-3086"),
                                          ("C07", GOLD), ("D11", "HM-6502"))):
        x, y = 72 + index % 2 * 673, 247 + index // 2 * 317
        draw.rounded_rectangle((x, y, x + 595, y + 259), 19, fill="#f9fbfb", outline="#a7b8bf", width=3)
        draw.rounded_rectangle((x + 48, y + 45, x + 546, y + 212), 10, fill="#1b3540")
        draw.rectangle((x + 48, y + 45, x + 59, y + 211), fill="#daa955")
        text((x + 84, y + 68), f"NODE {node}", 49, "#ffffff")
        text((x + 85, y + 134), f"SERIAL  {serial}", 39, "#f2d6a4")
    return image


class TransformersClient:
    def __init__(self, model, processor, torch):
        self.model = model
        self.processor = processor
        self.torch = torch

    def generate(self, image, prompt, pixels, max_tokens):
        start = perf_counter()
        view = resize(image, pixels)
        inputs = self.processor.apply_chat_template([{"role": "user", "content": [
            {"type": "image", "image": view}, {"type": "text", "text": prompt},
        ]}], tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to("cuda")
        self.torch.cuda.synchronize()
        prepare_ms = ms(start)
        start = perf_counter()
        with self.torch.inference_mode():
            ids = self.model.generate(**inputs, do_sample=False, max_new_tokens=max_tokens)
        self.torch.cuda.synchronize()
        generation_ms = ms(start)
        prompt_tokens = inputs["input_ids"].shape[1]
        output = ids[0, prompt_tokens:]
        return {
            "text": self.processor.decode(output, skip_special_tokens=True),
            "image_size": list(view.size),
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": len(output)},
            "prepare_ms": prepare_ms, "generation_ms": generation_ms,
            # The router expects this field. This backend only measures completion.
            "start_to_first_ms": None,
        }


def main():
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoProcessor

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs/capture-demo"))
    args = parser.parse_args()
    model_id, revision = MODELS["2b"]
    source = args.model_path or model_id
    options = {"local_files_only": True} if args.model_path else {"revision": revision}
    processor = AutoProcessor.from_pretrained(source, **options)
    model = AutoModelForImageTextToText.from_pretrained(
        source, device_map={"": 0}, dtype=torch.bfloat16, attn_implementation="sdpa", **options,
    ).eval()
    image = test_image()
    client = TransformersClient(model, processor, torch)
    predict(client, image, {"question": QUESTION}, "adaptive")
    result = predict(client, image, {"question": QUESTION}, "adaptive")
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "demo-input.png"
    image.save(path)
    write_json(args.out / "demo-capture.json", {
        "model": model_id, "revision": revision, "gpu": torch.cuda.get_device_name(0),
        "transformers": transformers.__version__, "precision": "BF16", "strategy": "adaptive",
        "warmup_requests": 1, "question": QUESTION, "gold": GOLD, "original_size": list(image.size),
        "image_sha256": sha256(path.read_bytes()), **result,
    })


if __name__ == "__main__":
    main()
