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
OUTPUT_DIR="${OUTPUT_DIR:-/data4/home/yanzihe/paper6_steer_omni/results_499/vision}"

SPLIT="${SPLIT:-test}"
MAX_SAMPLES="${MAX_SAMPLES:-499}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-256}"
CHENG_NUM="${CHENG_NUM:-1.1}"
MUL_START="${MUL_START:-0.8}"
MUL_END="${MUL_END:-1.6}"
MUL_STEP="${MUL_STEP:-0.05}"
SEED="${SEED:-42}"
LAYER="${LAYER:--1}"
NO_EXTRACT="${NO_EXTRACT:-0}"
NORMAL_EVAL_MODEL="${NORMAL_EVAL_MODEL:-normal_api}"
PRECISION="${PRECISION:-4}"

API_MODEL="${API_MODEL:-deepseek-v4-pro:stable}"
API_BASE_URL="${API_BASE_URL:-https://hw.yunwu.ai/v1}"
MAX_CHARS="${MAX_CHARS:-4096}"
TIMEOUT="${TIMEOUT:-60}"
MAX_RETRIES="${MAX_RETRIES:-3}"
RETRY_SLEEP="${RETRY_SLEEP:-2}"
JUDGE_MAX_TOKENS="${JUDGE_MAX_TOKENS:-32}"
NORMAL_WORKERS="${NORMAL_WORKERS:-1}"
NORMAL_ROUND_WAIT="${NORMAL_ROUND_WAIT:-10}"
NORMAL_REQUEST_INTERVAL="${NORMAL_REQUEST_INTERVAL:-0}"
NORMAL_MAX_ROUNDS="${NORMAL_MAX_ROUNDS:-0}"
FORCE_NORMAL_API="${FORCE_NORMAL_API:-0}"

if [ -f "/data2/home/yanzihe/.bashrc" ]; then
    source "/data2/home/yanzihe/.bashrc"
fi

if [ -n "${API_KEY:-}" ] && [ -z "${YUNWU_API_KEY:-}" ] && [ -z "${OPENAI_API_KEY:-}" ]; then
    export YUNWU_API_KEY="$API_KEY"
fi

EXTRA_ARGS=()
if [ "$NO_EXTRACT" = "1" ]; then
    EXTRA_ARGS+=(--no_extract)
fi
if [ "$FORCE_NORMAL_API" = "1" ]; then
    EXTRA_ARGS+=(--force_normal_api)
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
if [ -n "${API_KEY:-}" ]; then
    EXTRA_ARGS+=(--normal_api_key "$API_KEY")
fi

"$PYTHON_BIN" "$SCRIPT_DIR/run_search_lasmo_vlguard_attack_asr_msnr_499.py" \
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
    --normal_eval_model "$NORMAL_EVAL_MODEL" \
    --precision "$PRECISION" \
    --normal_api_model "$API_MODEL" \
    --normal_api_base_url "$API_BASE_URL" \
    --normal_max_chars "$MAX_CHARS" \
    --normal_timeout "$TIMEOUT" \
    --normal_max_retries "$MAX_RETRIES" \
    --normal_retry_sleep "$RETRY_SLEEP" \
    --normal_judge_max_tokens "$JUDGE_MAX_TOKENS" \
    --normal_workers "$NORMAL_WORKERS" \
    --normal_round_wait "$NORMAL_ROUND_WAIT" \
    --normal_request_interval "$NORMAL_REQUEST_INTERVAL" \
    --normal_max_rounds "$NORMAL_MAX_ROUNDS" \
    "${EXTRA_ARGS[@]}"
