import argparse
import gc
import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy
from huggingface_hub import snapshot_download
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoProcessor,
    BitsAndBytesConfig,
    Qwen3VLForConditionalGeneration,
    Trainer,
    TrainingArguments,
    set_seed,
)

from .core import (
    ANSWER_PROMPT, BOX_PROMPT, LOW_PIXELS, MODELS, coordinate_token_positions,
    open_image, read_jsonl, resize, sha256, write_json,
)


def load(size, quantized=False, model_path=None):
    repo, revision = MODELS[size]
    snapshot = str(model_path) if model_path is not None else snapshot_download(repo, revision=revision)
    options = {}
    if quantized:
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
            llm_int8_skip_modules=["visual", "lm_head"],
        )
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        snapshot, dtype=torch.bfloat16, device_map={"": 0},
        attn_implementation="sdpa", **options,
    )
    processor = AutoProcessor.from_pretrained(snapshot)
    return model, processor


class Collator:
    def __init__(self, processor, base, mode, pixels, max_length, track_box=False):
        self.processor = processor
        self.base = base
        self.mode = mode
        self.pixels = pixels
        self.max_length = max_length
        self.track_box = track_box

    def messages(self, row):
        prompt = BOX_PROMPT if self.mode == "evidence" else ANSWER_PROMPT
        image = resize(open_image(self.base / row["image"]), self.pixels)
        content = [{"type": "image", "image": image}, {"type": "text", "text": row["question"] + "\n" + prompt}]
        return [{"role": "user", "content": content}]

    def __call__(self, rows):
        # One image per microbatch. Apply the same chat template for both prefixes.
        (row,) = rows
        messages = self.messages(row)
        prefix = self.processor.apply_chat_template(
            messages, tokenize=True, return_dict=True, return_tensors="pt", add_generation_prompt=True,
        )
        answer = row["answer"]
        if self.mode == "evidence":
            answer = json.dumps({"box": row["box"], "answer": answer}, ensure_ascii=False, separators=(",", ":"))
        conversation = messages + [{"role": "assistant", "content": [{"type": "text", "text": answer}]}]
        full = self.processor.apply_chat_template(
            conversation,
            tokenize=True, return_dict=True, return_tensors="pt",
        )
        ids = full["input_ids"]
        length = prefix["input_ids"].shape[1]
        if not torch.equal(ids[:, :length], prefix["input_ids"]) or ids.shape[1] <= length:
            raise ValueError(f"assistant-only masking failed for {row['id']}")
        if ids.shape[1] > self.max_length:
            raise ValueError(f"{row['id']} has {ids.shape[1]} tokens, limit {self.max_length}")
        full["labels"] = ids.clone()
        full["labels"][:, :length] = -100
        if self.track_box:
            text = self.processor.apply_chat_template(conversation, tokenize=False)
            prefix_text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            if not text.startswith(prefix_text + answer):
                raise ValueError(f"assistant text alignment failed for {row['id']}")
            tokenized = self.processor.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
            suffix = ids[0, length:].tolist()
            if tokenized["input_ids"][-len(suffix):] != suffix:
                raise ValueError(f"assistant token alignment failed for {row['id']}")
            offsets = tokenized["offset_mapping"][-len(suffix):]
            box_mask = torch.zeros_like(ids, dtype=torch.bool)
            for i in coordinate_token_positions(answer, len(prefix_text), offsets):
                box_mask[0, length + i] = True
            if not box_mask.any() or box_mask.sum().item() >= len(suffix):
                raise ValueError(f"coordinate token mask invalid for {row['id']}")
            full["box_token_mask"] = box_mask
        return dict(full)


def matched_output_loss(model, inputs, weight):
    labels = inputs["labels"][:, 1:]
    coordinate = inputs["box_token_mask"][:, 1:]
    supervised = labels != -100
    output = model(**{k: v for k, v in inputs.items() if k not in ("box_token_mask", "labels")},
                   use_cache=False)
    logits = output.logits[:, :-1]
    common = supervised & ~coordinate
    loss = cross_entropy(logits[common].float(), labels[common])
    if weight:
        loss = loss + weight * cross_entropy(logits[coordinate].float(), labels[coordinate])
    return loss, output


class MeasuredTrainer(Trainer):
    def __init__(self, *args, box_loss_weight=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.traces = []
        self.box_loss_weight = box_loss_weight
        if box_loss_weight is not None:
            self.model_accepts_loss_kwargs = False

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if self.box_loss_weight is None:
            return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
        loss, output = matched_output_loss(model, inputs, self.box_loss_weight)
        return (loss, output) if return_outputs else loss

    def training_step(self, model, inputs, num_items_in_batch=None):
        length = inputs["input_ids"].shape[1]
        labels = (inputs["labels"] != -100).sum().item()
        coordinate = inputs.get("box_token_mask")
        coordinate_count = coordinate.sum().item() if coordinate is not None else None
        result = super().training_step(model, inputs, num_items_in_batch)
        self.traces.append({
            "optimizer_step": self.state.global_step + 1,
            "sequence_tokens": length, "supervised_tokens": labels,
            **({"coordinate_tokens": coordinate_count,
                "active_supervised_tokens": labels - (coordinate_count if self.box_loss_weight == 0 else 0)}
               if coordinate_count is not None else {}),
            "microbatch_loss": result.item(),
        })
        return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--model-path", type=Path, help="local copy of the pinned base snapshot")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("answer", "evidence"), default="evidence")
    parser.add_argument("--box-loss-weight", type=float,
                        help="matched JSON objective: common-token CE plus weighted coordinate-token CE")
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--save-steps", type=int, default=25)
    parser.add_argument("--accumulation", type=int, default=1)
    parser.add_argument("--pixels", type=int, default=LOW_PIXELS)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--qlora", action="store_true")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--merge-adapter", type=Path)
    args = parser.parse_args()
    if args.box_loss_weight is not None and (
        args.mode != "evidence" or not math.isfinite(args.box_loss_weight) or args.box_loss_weight < 0
    ):
        parser.error("--box-loss-weight requires evidence mode and a finite nonnegative value")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 CUDA GPU is required")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise RuntimeError("pipeline supports one GPU")
    set_seed(args.seed)
    if args.merge_adapter:
        model, processor = load(args.model, model_path=args.model_path)
        model = PeftModel.from_pretrained(model, args.merge_adapter).merge_and_unload(safe_merge=True)
        model.save_pretrained(args.out)
        processor.save_pretrained(args.out)
        write_json(args.out / "provenance.json", {
            "base_model": MODELS[args.model],
            "adapter_config_sha256": sha256((args.merge_adapter / "adapter_config.json").read_bytes()),
            "adapter_sha256": sha256((args.merge_adapter / "adapter_model.safetensors").read_bytes()),
        })
        return
    if args.manifest is None:
        parser.error("--manifest is required for training")
    invocation = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    rows = read_jsonl(args.manifest)
    if not rows or args.steps < 1:
        raise ValueError("training requires rows and at least one optimizer step")
    model, processor = load(args.model, args.qlora, model_path=args.model_path)
    collator = Collator(processor, args.manifest.parent, args.mode, args.pixels, args.max_length,
                       track_box=args.box_loss_weight is not None)
    report = {
        "model": MODELS[args.model], "gpu": torch.cuda.get_device_name(0),
        "model_path": str(args.model_path) if args.model_path else None,
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "mode": args.mode, "qlora": args.qlora, "seed": args.seed,
        "box_loss_weight": args.box_loss_weight,
        "manifest_sha256": sha256(args.manifest.read_bytes()), "rows": len(rows),
        "pixels": args.pixels, "max_length": args.max_length, "resume": str(args.resume) if args.resume else None,
        "started_utc": invocation, "steps_requested": args.steps, "accumulation": args.accumulation,
    }
    if args.smoke:
        prompt = processor.apply_chat_template(
            collator.messages(rows[0]), tokenize=True, return_dict=True,
            return_tensors="pt", add_generation_prompt=True,
        ).to("cuda")
        torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.inference_mode():
            output = model.eval().generate(**prompt, do_sample=False, max_new_tokens=64)
        torch.cuda.synchronize()
        generated = output[0, prompt["input_ids"].shape[1]:]
        report["base_prediction"] = processor.decode(generated, skip_special_tokens=True)
        report["base_generated_tokens"] = generated.numel()
        report["base_generate_ms"] = (time.perf_counter() - started) * 1000
        write_json(args.out / "smoke-inference.json", report)
        del prompt, output, generated
    if args.qlora:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
        # PEFT's preparation can upcast frozen modules. Keep the unquantized vision stack BF16.
        model.model.visual.to(dtype=torch.bfloat16)
    model = get_peft_model(model, LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.0, bias="none",
        target_modules=r"model\.language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)",
    ))
    model.peft_config["default"].base_model_name_or_path, model.peft_config["default"].revision = MODELS[args.model]
    trainable = [(name, param) for name, param in model.named_parameters() if param.requires_grad]
    if not trainable or any(".language_model." not in name for name, _ in trainable):
        raise RuntimeError("LoRA must be confined to text layers")
    report["trainable_parameters"] = sum(param.numel() for _, param in trainable)
    reference = trainable[1][1]
    before = reference.detach().clone()
    model.config.use_cache = False
    trainer = MeasuredTrainer(
        model=model, train_dataset=rows, data_collator=collator,
        box_loss_weight=args.box_loss_weight,
        args=TrainingArguments(
            output_dir=str(args.out), max_steps=args.steps, per_device_train_batch_size=1,
            gradient_accumulation_steps=args.accumulation, learning_rate=2e-4, optim="adamw_torch",
            lr_scheduler_type="constant", seed=args.seed, data_seed=args.seed,
            bf16=True, gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
            remove_unused_columns=False, save_steps=args.save_steps, save_total_limit=2,
            logging_steps=1, report_to=[], dataloader_num_workers=0,
        ),
    )
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    metrics = trainer.train(resume_from_checkpoint=str(args.resume) if args.resume else None).metrics
    torch.cuda.synchronize()
    report.update(
        metrics=metrics, train_seconds=time.perf_counter() - started,
        peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
        peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
        optimizer_steps_total=trainer.state.global_step,
        sequence_tokens_this_invocation=sum(row["sequence_tokens"] for row in trainer.traces),
        supervised_tokens_this_invocation=sum(row["supervised_tokens"] for row in trainer.traces),
        microbatches=trainer.traces, sampled_lora_tensor_changed=not torch.equal(reference, before),
    )
    if not math.isfinite(metrics["train_loss"]) or any(
        not math.isfinite(row["microbatch_loss"]) for row in trainer.traces
    ):
        raise RuntimeError("non-finite loss")
    adapter = args.out / "adapter"
    trainer.save_model(str(adapter))
    if args.smoke:
        if not report["sampled_lora_tensor_changed"]:
            raise RuntimeError("smoke optimizer did not change the sampled LoRA tensor")
        batch = {key: value.to("cuda") for key, value in collator([rows[0]]).items()}
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            model.eval()
            expected = (model(**batch).loss if args.box_loss_weight is None
                        else matched_output_loss(model, batch, args.box_loss_weight)[0]).item()
        del trainer, model, trainable, reference, before
        gc.collect()
        torch.cuda.empty_cache()
        base, _ = load(args.model, args.qlora, model_path=args.model_path)
        if args.qlora:
            base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=False)
            base.model.visual.to(dtype=torch.bfloat16)
        reloaded = PeftModel.from_pretrained(base, adapter).eval()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            actual = (reloaded(**batch, use_cache=False).loss if args.box_loss_weight is None
                      else matched_output_loss(reloaded, batch, args.box_loss_weight)[0]).item()
        report["reload"] = {"saved_loss": expected, "reloaded_loss": actual}
        if not math.isclose(expected, actual, rel_tol=1e-3, abs_tol=1e-3):
            raise RuntimeError(f"reloaded adapter loss mismatch: {expected} != {actual}")
    write_json(args.out / "invocations" / f"{invocation}.json", report)
    write_json(args.out / "train.json", report)


if __name__ == "__main__":
    main()
