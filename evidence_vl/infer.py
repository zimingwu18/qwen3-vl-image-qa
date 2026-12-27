import base64
import io
import json
import time
from urllib.request import Request, urlopen

from .core import ANSWER_PROMPT, BOX_PROMPT, HIGH_PIXELS, LOW_PIXELS, MCQ_PROMPT, evidence, option_letter, pixel_box, question_text, resize

STRATEGIES = ("low", "high", "always", "adaptive", "evidence", "oracle")


def ms(start):
    return (time.perf_counter() - start) * 1000


class Client:
    def __init__(self, url, model, timeout=90):
        self.url = url.rstrip("/") + "/chat/completions"
        self.model = model
        self.timeout = timeout

    def generate(self, image, prompt, pixels, max_tokens):
        started = time.perf_counter()
        image = resize(image, pixels)
        stream = io.BytesIO()
        image.save(stream, "PNG")
        encoded = base64.b64encode(stream.getvalue()).decode("ascii")
        payload = {
            "model": self.model, "temperature": 0, "seed": 17, "max_tokens": max_tokens,
            "stream": True, "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + encoded}},
                {"type": "text", "text": prompt},
            ]}],
        }
        request = Request(self.url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
        prepared_ms = ms(started)
        sent = time.perf_counter()
        pieces, usage, ttft, finish, done = [], {}, None, None, False
        with urlopen(request, timeout=self.timeout) as response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                body = line[5:].strip()
                if body == b"[DONE]":
                    done = True
                    break
                event = json.loads(body)
                if "error" in event:
                    raise RuntimeError(str(event["error"]))
                if event.get("usage"):
                    usage = event["usage"]
                for choice in event.get("choices", []):
                    finish = choice.get("finish_reason") or finish
                    content = choice.get("delta", {}).get("content")
                    if content:
                        if ttft is None:
                            ttft = ms(sent)
                        pieces.append(content)
        if not done or not finish or not pieces:
            raise RuntimeError("incomplete or empty generation stream")
        return {
            "text": "".join(pieces), "usage": usage, "finish_reason": finish,
            "image_size": list(image.size), "prepare_ms": prepared_ms,
            "api_ms": ms(sent), "api_ttft_ms": ttft, "start_to_first_ms": prepared_ms + ttft,
        }


def predict(client, image, row, strategy, area_limit=0.25, pad=0.15, max_tokens=96, started=None):
    if started is None:
        started = time.perf_counter()
    text = question_text(row)
    mcq = "choices" in row
    answer_prompt = MCQ_PROMPT if mcq else ANSWER_PROMPT
    answer_prompt = text + "\n" + answer_prompt
    locate_prompt = text + "\n" + BOX_PROMPT
    if mcq:
        locate_prompt += ' Put one option letter (A, B, C or D) in the JSON "answer" field.'
    calls = []
    offsets = []

    def generate(stage, view, prompt, pixels):
        offsets.append(ms(started))
        result = client.generate(view, prompt, pixels, max_tokens)
        calls.append({"stage": stage, **result})
        return result["text"]

    box = None
    crop = False
    crop_ms = 0.0
    reason = "full_image"
    if strategy in {"low", "high"}:
        answer = generate("answer", image, answer_prompt, LOW_PIXELS if strategy == "low" else HIGH_PIXELS)
    else:
        if strategy == "oracle":
            box, answer, crop, reason = row["box"], "", True, "annotation"
        else:
            box, answer = evidence(generate("locate", image, locate_prompt, LOW_PIXELS))
            reason = "invalid_box" if box is None else "evidence_only"
            if box is not None and strategy in {"always", "adaptive"}:
                area = (box[2] - box[0]) * (box[3] - box[1]) / 1_000_000
                missing = option_letter(answer) is None if mcq else not answer.strip()
                crop = strategy == "always" or missing or area <= area_limit
                reason = "always" if strategy == "always" else (
                    "missing_answer" if missing else "small_box" if crop else "large_box"
                )
        if crop:
            crop_start = time.perf_counter()
            region = image.crop(pixel_box(box, image.size, pad))
            crop_ms = ms(crop_start)
            answer = generate("crop_answer", region, answer_prompt, HIGH_PIXELS)
        elif strategy == "always":
            # Preserve two calls even when localization fails. Record the full-image fallback.
            reason = "invalid_box_high_fallback"
            answer = generate("high_fallback", image, answer_prompt, HIGH_PIXELS)
    first_content = calls[0]["start_to_first_ms"]
    final_content = calls[-1]["start_to_first_ms"]
    return {
        "box": box, "crop": crop, "routing_reason": reason, "crop_ms": crop_ms,
        "answer": answer.strip(), "calls": calls, "e2e_ms": ms(started),
        "first_stage_ttft_ms": offsets[0] + first_content if first_content is not None else None,
        "final_stage_ttft_ms": offsets[-1] + final_content if final_content is not None else None,
    }
