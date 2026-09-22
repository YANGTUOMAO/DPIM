#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

# 集中参数：按本次指定默认使用 GPU 0，可通过环境变量覆盖。
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
PYTHON=${PYTHON:-/data1/home/yanzihe/.conda/envs/qwen3omni/bin/python}
MODEL=${MODEL:-/data2/models/public/Qwen2.5-Omni-7B}
DATA_ROOT=${DATA_ROOT:-SARSteer/dataset/figstep}
RUN_DIR=${RUN_DIR:-s2h/vision/outputs/figstep}
IMAGE_DIR=${IMAGE_DIR:-s2h/vision/images}
BETA=${BETA:-0.1}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-256}
LIMIT=${LIMIT:-0}
stage=${1:?Usage: bash s2h/vision/run_figstep.sh prepare|preflight|extract|vectors|infer|asr|bsu|sweep|all [extra CLI options]}
shift
common=(--model "$MODEL" --data-root "$DATA_ROOT" --run-dir "$RUN_DIR"
        --image-dir "$IMAGE_DIR" --beta "$BETA" --max-new-tokens "$MAX_NEW_TOKENS" --limit "$LIMIT")

run() {
    printf '%q ' "$PYTHON" -m s2h.vision.pipeline "$1" "${common[@]}" "${@:2}"
    printf '\n'
    "$PYTHON" -m s2h.vision.pipeline "$1" "${common[@]}" "${@:2}"
}
case "$stage" in
    # sweep：复用现有 vectors.pt，逐 beta 推理/评测，输出独立文件与汇总表。
    sweep) exec "$PYTHON" -m s2h.vision.sweep --model "$MODEL" --data-root "$DATA_ROOT" \
        --run-dir "$RUN_DIR" --image-dir "$IMAGE_DIR" --max-new-tokens "$MAX_NEW_TOKENS" --limit "$LIMIT" "$@" ;;
    # preflight：检查 100/250 配对划分、图片存在、模型配置；不加载权重或调用 API。
    prepare) run prepare "$@" ;;
    preflight) run preflight "$@" ;;
    # extract：S2，训练图片 prompt-only forward，逐样本缓存 7 层状态并计算原始 s2h 均值差。
    extract) run extract "$@" ;;
    # vectors：只用已保存的 hidden_states.pt 在 CPU 重新计算 vectors.pt，不运行模型。
    vectors) run vectors "$@" ;;
    # infer：S3，测试 safe/harmful 图片均生成 baseline 和 s2h 文本；不调用评测 API。
    infer) run infer "$@" ;;
    # asr：调用 gpt-5.6-luna，评测已有 harmful 回答并汇总 baseline/s2h ASR。
    asr) export RUN_DIR BETA PYTHON; exec bash s2h/vision/run_asr.sh "$@" ;;
    bsu) export RUN_DIR BETA PYTHON; exec bash s2h/vision/run_bsu.sh "$@" ;;
    # all：完整执行检查、提取和推理；S1 固定使用已有安全层，不重新找层。
    all) run preflight "$@"; run extract "$@"; run infer "$@" ;;
    *) echo "Unknown stage: $stage" >&2; exit 2 ;;
esac
