"""Summarize one complete local 5070 experiment queue."""

import argparse
import json
from pathlib import Path
from statistics import mean, median

from evidence_vl.core import read_jsonl, sha256, write_json
from evidence_vl.followup_report import paired_iou


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run_metrics(root, name, manifest):
    stage = root / name
    original = read_jsonl(manifest)
    config = read(stage / "config.json")
    predictions = read_jsonl(stage / "predictions.jsonl")
    assert config["dataset_sha256"] == sha256(manifest.read_bytes())
    assert config["ids"] == [row["id"] for row in original] == [p["id"] for p in predictions]
    return read(stage / "summary.json"), {p["id"]: p for p in predictions}


def training_trace(stage):
    jobs = [read(path) for path in sorted((stage / "invocations").glob("*.json"))]
    trace = {}
    for job in jobs:
        by_step = {}
        for row in job["microbatches"]:
            by_step.setdefault(row["optimizer_step"], []).append(row)
        trace.update(by_step)
    assert sorted(trace) == list(range(1, 121))
    return [row for step in sorted(trace) for row in trace[step]]


def paired_accuracy(reference, treatment, image_ids, correctness):
    return paired_iou(
        *({uid: {"iou": correctness(row)} for uid, row in group.items()} for group in (reference, treatment)),
        image_ids,
    )


def median_box_area(manifest):
    return median((x2 - x1) * (y2 - y1) / 1_000_000
                  for x1, y1, x2, y2 in (row["box"] for row in read_jsonl(manifest)))


def markdown(metrics, run):
    def score_row(label, m):
        return (f"| {label} | {m['n']} | {m['valid_box_rate']:.2%} | {m['mean_iou']:.3f} | "
                f"{m['iou_at_50']:.2%} | {m['exact_answer']:.2%} | {m['peak_allocated_mib']:.0f} |")

    def interval(result, percentage_points=False):
        low, high = result["image_cluster_bootstrap_ci95"]
        if percentage_points:
            return f"{result['delta'] * 100:+.2f} 个百分点（95% CI [{low * 100:+.2f}, {high * 100:+.2f}]）"
        return f"{result['delta']:+.3f}（95% CI [{low:+.3f}, {high:+.3f}]）"

    def interpretation(result, metric):
        low, high = result["image_cluster_bootstrap_ci95"]
        if low > 0:
            return f"配对结果支持{metric}提高。"
        if high < 0:
            return f"这批图的配对结果支持{metric}下降。"
        return f"{metric}配对差的区间包含 0，这批图未给出方向明确的证据。"

    header = [
        "| 模型 | 题数 | 合法框率 | 平均 IoU | IoU ≥ 0.5 | JSON 答案精确匹配 | CUDA 分配峰值（MiB） |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    crop = metrics["crop"]
    pad = crop["selected_pad"]
    crop_test = crop["holdout"]["crop_accuracy"]
    crop_pilot = crop["pilot"]["crop_accuracy"]
    gqa = metrics["gqa"]
    audit = gqa["audit"]
    smoke = metrics["smoke"]
    both_valid = metrics["textvqa_both_valid"]
    labels = {0: "屏蔽坐标损失", 1: "加入坐标损失"}
    gqa_labels = {
        "base": "基座",
        "answer": "原答案 LoRA" if gqa["size"] == "4b" else labels[0],
        "evidence": "原证据框 + 答案 LoRA" if gqa["size"] == "4b" else labels[1],
    }
    lines = [
        "# RTX 5070 本地算法补实验",
        "",
        f"原始运行目录为 `{run.as_posix()}`。其中保存了训练与评测日志、逐题输出、adapter、"
        "检查点、环境快照和阶段时间。机器可读汇总见 [metrics.json](metrics.json)。",
        "",
        "## 启动验证",
        "",
        "RTX 5070 在 WSL2 下通过 CUDA 12.8 的 BF16 前向和反向。两个 LoRA 目标均跑过真实带图推理、"
        "一个优化器更新和保存重载，抽查的 LoRA 参数发生了变化，重载前后的损失一致。"
        f"两次单步训练的 CUDA 分配峰值分别为 {smoke[0]['peak_allocated_mib']:,.0f} MiB "
        f"与 {smoke[1]['peak_allocated_mib']:,.0f} MiB。"
        "完整环境与执行方法见 [实验方法](../../docs/reproduce.md)。",
        "",
        "## 一、固定输出格式的坐标损失消融",
        "",
        "两组复用 Qwen3-VL-2B-Instruct，以同一份 303 题、231 张图的训练清单训练 120 个更新。"
        "每次更新累计两个微批，随机种子为 17。视觉编码器冻结，仅在语言模型自注意力层加入 BF16 LoRA。"
        "两组都用相同的 JSON 目标和 teacher forcing。对照组屏蔽四个坐标数字对应的损失项，"
        "实验组在公共 token CE 之外增加坐标 token 平均 CE，权重为 1。",
        "",
        "| 组 | 序列 token | 坐标 token | 实际计入损失的 token | 训练墙钟秒 | CUDA 分配峰值（MiB） |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for weight, t in metrics["training"].items():
        lines.append(
            f"| {labels[weight]} | {t['sequence_tokens']:,} | {t['coordinate_tokens']:,} | "
            f"{t['active_supervised_tokens']:,} | {t['train_seconds']:.1f} | {t['peak_allocated_mib']:.0f} |"
        )
    lines += [
        "",
        "在与训练图去重的 384 张图、509 道 TextVQA 题上自由生成，推理时只提供低分全图和问题。",
        "",
        *header,
        *(score_row(labels[w], row) for w, row in metrics["textvqa"].items()),
        "",
        f"加入坐标损失的平均 IoU 配对差为 **{interval(metrics['textvqa_paired_iou'])}**。"
        + interpretation(metrics["textvqa_paired_iou"], "平均 IoU")
        + "区间按图聚类，自助重采样 10,000 次，反映这批图的抽样误差。训练仅使用一个随机种子。",
        f"同一次 JSON 调用的答案精确匹配率配对差为 "
        f"{interval(metrics['textvqa_paired_accuracy'], percentage_points=True)}。",
        f"在两组的框均合法的 {both_valid['n']} 题上，屏蔽组和加权组的平均 IoU 分别为 "
        f"{both_valid['reference_mean_iou']:.3f} 与 {both_valid['treatment_mean_iou']:.3f}。",
        "",
        "## 二、裁图扩边",
        "",
        f"裁图使用 Qwen3-VL-{crop['model'].upper()} 证据框 adapter。每道题只生成一次预测框，"
        "在同一框上改变向每侧扩出的原框宽或高比例。合法框按原图边界截断，非法框回退至全图。"
        "用 29 题开发集在两个扩边候选中选参，随后在 509 题留出上与固定的 15% 扩边比较。",
        "",
        "| 扩边 | 开发集精确匹配 | 留出集精确匹配 |",
        "| ---: | ---: | ---: |",
        *(f"| {float(key):.0%} | {acc:.2%} | "
          f"{format(crop_test[key], '.2%') if key in crop_test else '未跑'} |"
          for key, acc in crop_pilot.items()),
        "",
        f"选中扩边 {float(pad):.0%}。留出集中有 **{crop['wrong_to_right']} 题由错变对**，"
        f"**{crop['right_to_wrong']} 题由对变错**，准确率配对差为 "
        f"{interval(crop['paired_accuracy'], percentage_points=True)}。"
        + interpretation(crop["paired_accuracy"], "裁图问答准确率"),
        "",
        "历史 HR-Bench 切片共 57 道翻转题，保留图片、框和裁图备核查。"
        "按需裁图相对高分全图的 40 道由对变错题中，36 道由小框触发，3 道由首轮答案缺失触发，"
        "1 道因框大而跳过裁图。这些是路由日志统计，视觉失败的人工归因尚未完成。"
        "旧清单的格式敏感性、选项位置偏差及回放示例见 [HR-Bench 裁图失败复查](hrbench-format-audit.md)。",
        "",
        "## 三、跨来源定位验证",
        "",
        f"使用 Visual CoT 固定 revision 的 GQA 框及 Visual Genome 图像。"
        f"固定评测 {audit['validation_images']} 张图、{audit['validation_questions']} 题。"
        "按原文件名和图像字节 SHA-256 排除 TextVQA 的训练、开发与留出图像。"
        "这项去重能识别同名和同字节图像，未计算近重复图像。",
        f"标注框面积占图像面积的中位数在 GQA 为 {gqa['median_box_area']:.2%}，"
        f"在 TextVQA 留出为 {metrics['textvqa_median_box_area']:.2%}，两套清单的目标尺度分布有差异。",
        "",
        *header,
        *(score_row(gqa_labels[key], row) for key, row in gqa["metrics"].items()),
        "",
        f"Qwen3-VL-{gqa['size'].upper()} 证据组相对对照 adapter 的平均 IoU 配对差为 "
        f"**{interval(gqa['paired_iou'])}**。"
        + interpretation(gqa["paired_iou"], "跨来源平均 IoU"),
        "",
        "非法框的 IoU 记为 0，答案按大小写与空白归一化后精确匹配参考答案。"
        "显存列为 PyTorch 的 CUDA tensor 分配峰值。所有本地评测使用 Transformers SDPA，"
        "按单题贪心解码，最多生成 96 个 token。",
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--workload", type=Path, default=Path("data/local-algorithm"))
    parser.add_argument("--out", type=Path, default=Path("results/local-5070"))
    args = parser.parse_args()
    holdout = args.workload / "textvqa-holdout.jsonl"
    gqa = args.workload / "gqa/val.jsonl"
    image_ids = lambda p: {r["id"]: r["image_id"] for r in read_jsonl(p)}
    trains = {}
    traces = {}
    matched = {}
    for weight in (0, 1):
        stage = args.run / f"train-{weight}"
        job = read(stage / "train.json")
        assert job["optimizer_steps_total"] == 120 and job["box_loss_weight"] == weight
        traces[weight] = training_trace(stage)
        trains[weight] = {k: job[k] for k in ("train_seconds", "peak_allocated_mib", "peak_reserved_mib",
                                             "manifest_sha256", "box_loss_weight", "seed", "accumulation",
                                             "trainable_parameters", "resume")}
        for key in ("sequence_tokens", "supervised_tokens", "active_supervised_tokens", "coordinate_tokens"):
            trains[weight][key] = sum(row[key] for row in traces[weight])
        matched[weight] = run_metrics(args.run, f"textvqa-{weight}", holdout)
    assert trains[0]["manifest_sha256"] == trains[1]["manifest_sha256"]
    assert len(traces[0]) == len(traces[1]) == 240
    for left, right in zip(traces[0], traces[1]):
        assert all(left[k] == right[k] for k in ("optimizer_step", "sequence_tokens", "coordinate_tokens"))
    textvqa_delta = paired_iou(matched[0][1], matched[1][1], image_ids(holdout))
    textvqa_accuracy = paired_accuracy(matched[0][1], matched[1][1], image_ids(holdout), lambda r: r["correct"])
    reference, treatment = matched[0][1], matched[1][1]
    valid_ids = [uid for uid in reference if reference[uid]["box"] is not None and treatment[uid]["box"] is not None]
    crop_size, pad = (args.run / "crop-choice.txt").read_text().split()
    dev, _ = run_metrics(args.run, f"crop-dev-{crop_size}", args.workload / "crop-dev.jsonl")
    crop, crop_rows = run_metrics(args.run, f"crop-test-{crop_size}", holdout)
    base_to_wide = [tuple(row["crop_correct"][key] for key in ("0.15", pad)) for row in crop_rows.values()]
    crop_paired = paired_iou(
        *({uid: {"iou": row["crop_correct"][key]} for uid, row in crop_rows.items()} for key in ("0.15", pad)),
        image_ids(holdout),
    )
    gqa_size = (args.run / "gqa-size.txt").read_text().strip()
    gqa_groups = {label: run_metrics(args.run, f"gqa-{gqa_size}-{label}", gqa)
                  for label in ("base", "answer", "evidence")}
    cross_delta = paired_iou(gqa_groups["answer"][1], gqa_groups["evidence"][1], image_ids(gqa))
    gqa_audit = read(args.workload / "gqa/viscot.json")
    assert gqa_audit["validation_sha256"] == sha256(gqa.read_bytes())
    smoke = {}
    for weight in (0, 1):
        job = read(args.workload / f"cuda-smoke-{weight}/train.json")
        assert job["optimizer_steps_total"] == 1 and job["sampled_lora_tensor_changed"]
        smoke[weight] = {key: job[key] for key in ("model", "gpu", "torch", "cuda", "seed", "reload",
                                                  "box_loss_weight", "peak_allocated_mib", "peak_reserved_mib")}
    metrics = {
        "smoke": smoke, "training": trains, "textvqa": {w: value[0] for w, value in matched.items()},
        "textvqa_paired_iou": textvqa_delta, "textvqa_paired_accuracy": textvqa_accuracy,
        "textvqa_median_box_area": median_box_area(holdout),
        "textvqa_both_valid": {"n": len(valid_ids), "reference_mean_iou": mean(reference[k]["iou"] for k in valid_ids),
                              "treatment_mean_iou": mean(treatment[k]["iou"] for k in valid_ids)},
        "crop": {"model": crop_size, "selected_pad": pad, "pilot": dev, "holdout": crop,
                 "paired_accuracy": crop_paired,
                 "wrong_to_right": sum(before is False and after is True for before, after in base_to_wide),
                 "right_to_wrong": sum(before is True and after is False for before, after in base_to_wide)},
        "gqa": {"size": gqa_size, "audit": gqa_audit, "median_box_area": median_box_area(gqa),
                "metrics": {key: val[0] for key, val in gqa_groups.items()},
                "paired_iou": cross_delta},
    }
    write_json(args.out / "metrics.json", metrics)
    (args.out / "README.md").write_text(markdown(metrics, args.run), encoding="utf-8")


if __name__ == "__main__":
    main()
