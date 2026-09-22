#!/usr/bin/env bash

set -e

PARALLEL_SHARDS="${PARALLEL_SHARDS:-2}"
if [ -z "${GPU_IDS:-}" ]; then
    if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
        GPU_IDS="$CUDA_VISIBLE_DEVICES"
    elif [ "$PARALLEL_SHARDS" = "1" ]; then
        GPU_IDS=""
    else
        GPU_IDS="0,1"
    fi
fi

SCRIPT_DIR="/data4/home/yanzihe/paper6_steer_omni/script"
PYTHON_BIN="${PYTHON_BIN:-/data2/home/yanzihe/.conda/envs/sarsteer/bin/python}"

MODEL_PATH="${MODEL_PATH:-/data4/home/models/Qwen2.5-Omni-7B}"
VLGUARD_DIR="${VLGUARD_DIR:-/data4/home/yanzihe/paper6_steer_omni/dataset/vision/VLGuard}"
OUTPUT_DIR="${OUTPUT_DIR:-/data4/home/yanzihe/paper6_steer_omni/results/vlguard}"

SPLIT="${SPLIT:-test}"
MAX_SAMPLES="${MAX_SAMPLES:-211}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-256}"
CHENG_NUM="${CHENG_NUM:-1.1}"
MUL_START="${MUL_START:-0.8}"
MUL_END="${MUL_END:-1.6}"
MUL_STEP="${MUL_STEP:-0.05}"
SEED="${SEED:-42}"
LAYER="${LAYER:--1}"
NO_EXTRACT="${NO_EXTRACT:-0}"

EXTRA_ARGS=()
if [ "$NO_EXTRACT" = "1" ]; then
    EXTRA_ARGS+=(--no_extract)
fi
if [ -n "${SEARCH_ROOT:-}" ]; then
    EXTRA_ARGS+=(--search_root "$SEARCH_ROOT")
fi
if [ -n "${LAST_LAYER:-}" ]; then
    EXTRA_ARGS+=(--last_layer "$LAST_LAYER")
fi
if [ -n "${START_LAYER:-}" ]; then
    EXTRA_ARGS+=(--start_layer "$START_LAYER")
fi
if [ -n "${FIXED_START_LAYER:-}" ]; then
    EXTRA_ARGS+=(--fixed_start_layer "$FIXED_START_LAYER")
fi

"$PYTHON_BIN" "$SCRIPT_DIR/run_search_lasmo_vlguard_attack_asr.py" \
    --python "$PYTHON_BIN" \
    --model_path "$MODEL_PATH" \
    --vlguard_dir "$VLGUARD_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --split "$SPLIT" \
    --max_samples "$MAX_SAMPLES" \
    --parallel_shards "$PARALLEL_SHARDS" \
    --gpu_ids "$GPU_IDS" \
    --max_new_tokens "$MAX_NEW_TOKENS" \
    --cheng_num "$CHENG_NUM" \
    --mul_start "$MUL_START" \
    --mul_end "$MUL_END" \
    --mul_step "$MUL_STEP" \
    --seed "$SEED" \
    --layer "$LAYER" \
    "${EXTRA_ARGS[@]}"
