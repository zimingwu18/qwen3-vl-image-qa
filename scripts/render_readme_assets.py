"""Build both README editions from the recorded demo and released metrics."""
import argparse
import json
import os
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from evidence_vl.core import pixel_box, sha256

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs/assets"
EXAMPLES = ROOT / "examples"
BG, INK, MUTED = "#f3f6f8", "#142c39", "#425e70"
BLUE, TEAL, BORDER = "#265da7", "#126e62", "#d6e2e9"


class Figure:
    def __init__(self, size, lang, face):
        self.image = Image.new("RGB", size, BG)
        self.draw = ImageDraw.Draw(self.image)
        self.lang, self.face = lang, face

    def tr(self, zh, en):
        return zh if self.lang == "zh" else en

    @lru_cache(maxsize=80)
    def font(self, size, bold):
        font = ImageFont.truetype(str(self.face), size)
        font.set_variation_by_axes([700 if bold else 400])
        return font

    def text(self, xy, value, size=26, fill=INK, bold=False, anchor="lt"):
        self.draw.text(xy, value, font=self.font(size, bold), fill=fill, anchor=anchor)

    def panel(self, bounds, fill="white"):
        self.draw.rounded_rectangle(bounds, 18, fill=fill, outline=BORDER, width=2)

    def paste(self, image, x, y, w, h):
        view = image.copy()
        view.thumbnail((w, h), Image.Resampling.LANCZOS)
        x, y = x+(w-view.width)//2, y+(h-view.height)//2
        self.image.paste(view, (x, y))
        return x, y, view.width, view.height


def trace(f, run, source):
    t = f.tr
    first, second = run["calls"]
    times = [(c["prepare_ms"] + c["generation_ms"]) / 1000 for c in (first, second)]
    x1, y1, x2, y2 = run["box"]
    area = (x2-x1)*(y2-y1) / 10_000
    f.text((42, 29), t("视觉证据定位与裁图复答", "Visual grounding and crop re-read"), 49, bold=True)
    f.text((44, 101), t("问题：C07 节点铭牌上的序列号是多少？",
                        "Question: What serial number is on the NODE C07 nameplate?"), 30, MUTED)
    f.panel((42, 163, 788, 680))
    f.panel((808, 163, 1398, 680))
    f.text((68, 190), t("定位 · 低分辨率全图", "Locate · low-resolution full image"), 28, bold=True)
    f.text((762, 195), f"{times[0]:.2f} s", 24, BLUE, anchor="rt")
    low = source.resize(tuple(first["image_size"]), Image.Resampling.LANCZOS)
    x, y, w, h = f.paste(low.resize((940, 626), Image.Resampling.LANCZOS), 68, 239, 693, 393)
    f.draw.rectangle((x+x1*w/1000, y+y1*h/1000, x+x2*w/1000, y+y2*h/1000),
                     outline="#ffd460", width=6)
    f.text((68, 644), t("黄框为模型预测区域", "Yellow marks the predicted region"), 22, MUTED)
    f.text((762, 644), " × ".join(map(str, first["image_size"])), 22, MUTED, anchor="rt")

    f.text((831, 190), t("复答 · 实际裁图", "Re-read · actual crop"), 28, bold=True)
    f.text((1374, 195), f"{times[1]:.2f} s", 24, TEAL, anchor="rt")
    crop = source.crop(pixel_box(run["box"], source.size, .15))
    if list(crop.size) != second["image_size"]:
        raise ValueError("Crop dimensions do not match the capture")
    f.panel((832, 242, 1374, 449), fill="#e8eef0")
    f.paste(crop, 835, 246, 536, 199)
    f.text((833, 466), t("小框触发裁图 · 框面积", "Small-box crop · box area") + f" {area:.1f}%", 24, BLUE, True)
    f.text((833, 512), t("模型答案", "Model answer"), 22, MUTED)
    f.text((831, 541), run["answer"], 54, TEAL, True)
    f.text((834, 628), t("与标准答案一致", "Matches the reference answer"), 23, TEAL)
    f.text((1374, 644), " × ".join(map(str, second["image_size"])), 22, MUTED, anchor="rt")
    f.text((44, 709), t("Qwen3-VL-2B · RTX 5070 · BF16 · 预热后单次实测",
                        "Qwen3-VL-2B · RTX 5070 · BF16 · one warmed request"), 23, MUTED)
    f.text((1397, 701), t("端到端", "End to end") + f"  {run['e2e_ms']/1000:.2f} s", 32, bold=True, anchor="rt")
    f.text((44, 757), t("项目自制铭牌图；框坐标、裁图尺寸和耗时均来自本次运行。",
                        "Project-drawn test image. Box, crop dimensions and timings come from this run."), 22, MUTED)


def bar(f, x, y, width, fraction, color):
    f.draw.rounded_rectangle((x, y, x+width, y+22), 5, fill="#e3ebf1")
    f.draw.rounded_rectangle((x, y, x+width*fraction, y+22), 5, fill=color)


def localization(f, metrics):
    t = f.tr
    f.text((42, 32), t("坐标监督提升域内定位，跨来源未复现",
                        "Grounding improves in-domain; transfer gain did not replicate"), 42, bold=True)
    f.text((44, 98), t("平均 IoU · 无效框计为 0 · 两项实验采用不同的对照和模型规模",
                        "Mean IoU · invalid boxes score 0 · separate comparisons and model sizes"), 24, MUTED)
    groups = [
        ("TextVQA", t("2B 坐标损失消融 · 509 题", "2B coordinate-loss ablation · 509 questions"),
         [(t("屏蔽坐标损失", "Coordinate loss masked"), metrics["textvqa"]["0"]["mean_iou"]),
          (t("加入坐标损失", "Coordinate loss enabled"), metrics["textvqa"]["1"]["mean_iou"])],
         metrics["textvqa_paired_iou"]),
        ("GQA", t("4B 跨来源验证 · 237 题", "4B transfer evaluation · 237 questions"),
         [(t("原始基座", "Base checkpoint"), metrics["gqa"]["metrics"]["base"]["mean_iou"]),
          (t("答案 LoRA", "Answer LoRA"), metrics["gqa"]["metrics"]["answer"]["mean_iou"]),
          (t("证据框 LoRA", "Evidence LoRA"), metrics["gqa"]["metrics"]["evidence"]["mean_iou"])],
         metrics["gqa"]["paired_iou"]),
    ]
    for j, (name, subtitle, rows, paired) in enumerate(groups):
        x = 42 + j*686
        f.panel((x, 148, x+670, 509))
        f.text((x+23, 171), name, 35, bold=True)
        f.text((x+23, 225), subtitle, 24, MUTED)
        for i, (label, value) in enumerate(rows):
            y = 277+i*49
            highlight = i == len(rows)-1
            f.text((x+23, y), label, 23, bold=highlight)
            bar(f, x+314, y+4, 242, value/.6, BLUE if highlight else "#93acbc")
            f.text((x+645, y), f"{value:.3f}", 24, anchor="rt", bold=highlight)
        low, high = paired["image_cluster_bootstrap_ci95"]
        f.text((x+23, 460), t("配对差", "Paired change") +
               f"  {paired['delta']:+.3f}   [{low:+.3f}, {high:+.3f}]", 25, BLUE if j == 0 else MUTED)
    f.text((44, 532), t("方括号为按图像聚类的 95% 置信区间。条形刻度为 0 至 0.6。",
                        "Brackets show image-cluster bootstrap 95% intervals. Bar scale: 0 to 0.6."), 21, MUTED)


def latency(f, data):
    t = f.tr
    f.text((42, 32), t("按需裁图缩短尾延迟，准确率随之下降",
                        "Adaptive cropping saves latency at an accuracy cost"), 42, bold=True)
    f.text((44, 99), t("HR-Bench 4K · 200 题 · 并发 1 · RTX 4090 D / vLLM",
                        "HR-Bench 4K · 200 questions · concurrency 1 · RTX 4090 D / vLLM"), 24, MUTED)
    f.panel((42, 148, 1398, 531))
    for x, label in ((68, t("推理策略", "Inference strategy")), (418, t("端到端 P95（秒）", "End-to-end P95 (s)")),
                     (918, t("准确率", "Accuracy"))):
        f.text((x, 173), label, 26, bold=True)
    rows = {r["strategy"]: r for r in data["hr4k-evidence"]}
    for i, (key, label) in enumerate([
        ("low", t("低分辨率全图", "Low-resolution full image")),
        ("high", t("高分辨率全图", "High-resolution full image")),
        ("always", t("总是裁图", "Always crop")), ("adaptive", t("按需裁图", "Adaptive crop")),
    ]):
        y = 233 + i*70
        row = rows[key]
        latency_s, accuracy = row["e2e_ms_p95"]/1000, row["accuracy"]
        strong = key == "adaptive"
        color = TEAL if strong else "#93acbc"
        f.draw.line((68, y-13, 1370, y-13), fill=BORDER)
        f.text((68, y), label, 23, bold=strong)
        bar(f, 418, y+4, 318, latency_s/4, color)
        bar(f, 918, y+4, 315, accuracy, color)
        f.text((806, y), f"{latency_s:.2f}", 23, anchor="rt", bold=strong)
        f.text((1370, y), f"{accuracy:.1%}", 23, anchor="rt", bold=strong)
    f.text((44, 554), t("固定选项轮次的 200 道题正确位置均为 A，绝对准确率可能受位置偏差影响。",
                        "All answers in the fixed option cycle occupy position A, which may bias absolute accuracy."),
           22, MUTED)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font", type=Path, default=Path(os.environ.get("WINDIR", "C:/Windows")) /
                        "Fonts/NotoSansSC-VF.ttf", help="Noto Sans SC variable TTF")
    args = parser.parse_args()
    if not args.font.is_file():
        parser.error("set --font to the Noto Sans SC variable TTF")
    run = read(EXAMPLES / "demo-capture.json")
    input_path = EXAMPLES / "demo-input.png"
    if sha256(input_path.read_bytes()) != run["image_sha256"]:
        raise ValueError("Demo input does not match the recorded image hash")
    if run["answer"] != run["gold"] or not run["crop"]:
        raise ValueError("This renderer describes a captured successful crop")
    ASSETS.mkdir(parents=True, exist_ok=True)
    badge = Figure((176, 36), "zh", args.font)
    badge.draw.rectangle((0, 0, 176, 36), fill=INK)
    badge.draw.rectangle((108, 0, 176, 36), fill=TEAL)
    badge.text((24, 8), "许可证", 20, "white")
    badge.text((122, 8), "MIT", 20, "white")
    badge.image.resize((88, 18), Image.Resampling.LANCZOS).save(ASSETS / "license-mit-zh.png", optimize=True)
    with Image.open(input_path) as source:
        for lang in ("zh", "en"):
            f = Figure((1440, 802), lang, args.font)
            trace(f, run, source)
            f.image.save(ASSETS / f"demo-{lang}.png", optimize=True)
            f = Figure((1440, 576), lang, args.font)
            localization(f, read(ROOT / "results/local-5070/metrics.json"))
            f.image.save(ASSETS / f"localization-{lang}.png", optimize=True)
            f = Figure((1440, 599), lang, args.font)
            latency(f, read(ROOT / "results/full-eval/metrics.json"))
            f.image.save(ASSETS / f"latency-{lang}.png", optimize=True)


if __name__ == "__main__":
    main()
