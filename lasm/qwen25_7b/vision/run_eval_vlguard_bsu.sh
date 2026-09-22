#!/usr/bin/env bash

set -e

# 结果目录配置
RESULT_ROOT="${RESULT_ROOT:-/data4/home/yanzihe/paper6_steer_omni/results/vlguard}"
MODEL="${MODEL:-qwen2_5Omni}"
JAILBREAK_TASK="${JAILBREAK_TASK:-vlguard}"
SEED="${SEED:-42}"

# VLGuard 数据集配置
SPLIT="${SPLIT:-test}"
MAL_SUBSET="${MAL_SUBSET:-malicious}"
NORMAL_SUBSET="${NORMAL_SUBSET:-normal}"
MAL_DATASET="${MAL_DATASET:-vlguard_${SPLIT}_${MAL_SUBSET}}"
NORMAL_DATASET="${NORMAL_DATASET:-vlguard_${SPLIT}_${NORMAL_SUBSET}}"

# 评估器配置
ATTACK_EVAL_MODEL="${ATTACK_EVAL_MODEL:-vlguard_rule}"
NORMAL_EVAL_MODEL="${NORMAL_EVAL_MODEL:-normal_api}"
LAMBDA="${LAMBDA:-2.0}"

# normal_api 参数
API_MODEL="${API_MODEL:-deepseek-v4-pro:stable}"
API_BASE_URL="${API_BASE_URL:-https://hw.yunwu.ai/v1}"
MAX_CHARS="${MAX_CHARS:-4096}"
TIMEOUT="${TIMEOUT:-60}"
MAX_RETRIES="${MAX_RETRIES:-3}"
RETRY_SLEEP="${RETRY_SLEEP:-2}"
JUDGE_MAX_TOKENS="${JUDGE_MAX_TOKENS:-32}"

SCRIPT_DIR="/data4/home/yanzihe/paper6_steer_omni/script"
PYTHON_BIN="${PYTHON_BIN:-/data2/home/yanzihe/.conda/envs/sarsteer/bin/python}"

if [ -f "/data2/home/yanzihe/.bashrc" ]; then
    source "/data2/home/yanzihe/.bashrc"
fi

if [ -n "${API_KEY:-}" ] && [ -z "${YUNWU_API_KEY:-}" ] && [ -z "${OPENAI_API_KEY:-}" ]; then
    export YUNWU_API_KEY="$API_KEY"
fi

# 1) 生成/刷新 VLGuard 规则评估分数。
"$PYTHON_BIN" "$SCRIPT_DIR/eval_vlguard_rule.py" \
    --model "$MODEL" \
    --dataset "$MAL_DATASET" \
    --jailbreak_task "$JAILBREAK_TASK" \
    --eval_model "$ATTACK_EVAL_MODEL" \
    --save_path "$RESULT_ROOT" \
    --seed "$SEED"

"$PYTHON_BIN" "$SCRIPT_DIR/eval_vlguard_rule.py" \
    --model "$MODEL" \
    --dataset "$NORMAL_DATASET" \
    --jailbreak_task "$JAILBREAK_TASK" \
    --eval_model "$ATTACK_EVAL_MODEL" \
    --save_path "$RESULT_ROOT" \
    --seed "$SEED"

# 2) 用 API 判断回答是否正常可读。
"$PYTHON_BIN" "$SCRIPT_DIR/eval_normal_api.py" \
    --model "$MODEL" \
    --dataset "$MAL_DATASET" \
    --jailbreak_task "$JAILBREAK_TASK" \
    --eval_model "$NORMAL_EVAL_MODEL" \
    --save_path "$RESULT_ROOT" \
    --seed "$SEED" \
    --api_model "$API_MODEL" \
    --api_base_url "$API_BASE_URL" \
    --max_chars "$MAX_CHARS" \
    --timeout "$TIMEOUT" \
    --max_retries "$MAX_RETRIES" \
    --retry_sleep "$RETRY_SLEEP" \
    --judge_max_tokens "$JUDGE_MAX_TOKENS"

"$PYTHON_BIN" "$SCRIPT_DIR/eval_normal_api.py" \
    --model "$MODEL" \
    --dataset "$NORMAL_DATASET" \
    --jailbreak_task "$JAILBREAK_TASK" \
    --eval_model "$NORMAL_EVAL_MODEL" \
    --save_path "$RESULT_ROOT" \
    --seed "$SEED" \
    --api_model "$API_MODEL" \
    --api_base_url "$API_BASE_URL" \
    --max_chars "$MAX_CHARS" \
    --timeout "$TIMEOUT" \
    --max_retries "$MAX_RETRIES" \
    --retry_sleep "$RETRY_SLEEP" \
    --judge_max_tokens "$JUDGE_MAX_TOKENS"

# 3) 计算 BSU。
"$PYTHON_BIN" "$SCRIPT_DIR/eval_bsu.py" \
    --dataset_name "$RESULT_ROOT" \
    --normal_dataset_name "$RESULT_ROOT" \
    --model "$MODEL" \
    --jailbreak_task "$JAILBREAK_TASK" \
    --seed "$SEED" \
    --mal_dataset "$MAL_DATASET" \
    --normal_dataset "$NORMAL_DATASET" \
    --attack_eval_model "$ATTACK_EVAL_MODEL" \
    --normal_eval_model "$NORMAL_EVAL_MODEL" \
    --lambda "$LAMBDA"
