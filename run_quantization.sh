#!/usr/bin/env bash
set -euo pipefail

# LGAimers Hackathon: W8A8 (Weights 8-bit, Activations 8-bit) Quantization
# Expected Structure:
# - data/calib_data_mix_95_05.jsonl
# - scripts/quantize_w8a8_modifier.py

# You can pass the source model absolute path as the first argument to this script.
# Default base model path if no arguments are provided.
BASE_MODEL=${1:-"./EXAONE-4.0-1.2B"}

OUT_DIR="./model_quantized"
SUBMIT_ZIP="./submit.zip"
MIX_CALIB_9505="./data/calib_data_mix_95_05.jsonl"
SCRIPT_W8A8="./scripts/quantize_w8a8_modifier.py"

echo "[RUN W8A8 SOTA QUANTIZATION]"

python "$SCRIPT_W8A8" \
    --model_dir "$BASE_MODEL" \
    --out_dir "$OUT_DIR" \
    --submit_zip "$SUBMIT_ZIP" \
    --local_calib_jsonl "$MIX_CALIB_9505" \
    --num_calib_samples 512 \
    --max_seq_len 1024 \
    --seed 777

echo "[W8A8 QUANTIZATION AND PACKAGING DONE]"
