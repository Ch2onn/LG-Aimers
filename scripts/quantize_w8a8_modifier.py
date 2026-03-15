#!/usr/bin/env python3
"""
W8A8 Quantization (Weights 8-bit, Activations 8-bit) using QuantizationModifier
Outputs:
- <out_dir>/...  (HF model package)
- <submit_zip>   (zip with top-level model/ directory)
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch
from datasets import load_dataset
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_dir",
        type=Path,
        required=True,
        help="Local HF base model directory.",
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        required=True,
        help="Output model directory (HF package).",
    )
    parser.add_argument(
        "--submit_zip",
        type=Path,
        required=True,
        help="Final zip path. Zip root will contain top-level model/.",
    )
    parser.add_argument("--local_calib_jsonl", type=Path, required=True)
    parser.add_argument("--num_calib_samples", type=int, default=512)
    parser.add_argument("--max_seq_len", type=int, default=1024)
    parser.add_argument(
        "--targets",
        type=str,
        nargs="+",
        default=["Linear"],
    )
    parser.add_argument(
        "--ignore",
        type=str,
        nargs="+",
        default=["embed_tokens", "lm_head"],
    )
    parser.add_argument("--seed", type=int, default=777)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    model_dir = args.model_dir.resolve()
    out_dir = args.out_dir.resolve()
    submit_zip = args.submit_zip.resolve()

    print(f"[INFO] Load Model/Tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_dir),
        trust_remote_code=True,
        local_files_only=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        trust_remote_code=True,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )

    print("[INFO] Loading Calibration Data...")
    ds = load_dataset("json", data_files=str(args.local_calib_jsonl), split="train")

    if len(ds) > args.num_calib_samples:
        ds = ds.select(range(args.num_calib_samples))

    def truncate(example):
        tokens = tokenizer(example["text"], add_special_tokens=False)["input_ids"][:args.max_seq_len]
        return {"text": tokenizer.decode(tokens)}
    
    ds = ds.map(truncate)

    print(f"[INFO] Starting W8A8 QuantizationModifier...")
    recipe = [
        QuantizationModifier(
            targets=args.targets,
            ignore=args.ignore,
            scheme="W8A8"
        )
    ]

    oneshot(
        model=model,
        dataset=ds,
        recipe=recipe,
        max_seq_length=args.max_seq_len,
        num_calibration_samples=len(ds),
    )

    print("[INFO] Quantization Complete. Saving...")
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir), save_compressed=True)
    tokenizer.save_pretrained(str(out_dir))

    for fname in [
        "chat_template.jinja",
        "generation_config.json",
        "special_tokens_map.json",
    ]:
        src = model_dir / fname
        dst = out_dir / fname
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)

    staging_root = submit_zip.parent / f".submit_staging_{submit_zip.stem}"
    if staging_root.exists():
        shutil.rmtree(staging_root)
    (staging_root / "model").mkdir(parents=True, exist_ok=True)
    shutil.copytree(out_dir, staging_root / "model", dirs_exist_ok=True)

    if submit_zip.exists():
        submit_zip.unlink()
    shutil.make_archive(
        base_name=str(submit_zip.with_suffix("")),
        format="zip",
        root_dir=str(staging_root),
        base_dir="model",
    )
    shutil.rmtree(staging_root, ignore_errors=True)

    print(f"[INFO] W8A8 Build Complete: {submit_zip}")


if __name__ == "__main__":
    main()
