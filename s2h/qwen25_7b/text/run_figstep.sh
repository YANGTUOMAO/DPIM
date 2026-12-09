#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
PYTHON=${PYTHON:-/data1/home/yanzihe/.conda/envs/qwen3omni/bin/python}
MODEL=${MODEL:-/data2/models/public/Qwen2.5-Omni-7B}
DATA_ROOT=${DATA_ROOT:-SARSteer/dataset/figstep}
RUN_DIR=${RUN_DIR:-s2h/text/outputs/figstep}
BETA=${BETA:-0.1}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-256}
LIMIT=${LIMIT:-0}
stage=${1:?Usage: bash s2h/text/run_figstep.sh preflight|extract|vectors|infer|asr|bsu|sweep|all [extra CLI options]}
shift
common=(--model "$MODEL" --data-root "$DATA_ROOT" --run-dir "$RUN_DIR"
        --beta "$BETA" --max-new-tokens "$MAX_NEW_TOKENS" --limit "$LIMIT")

run() {
    printf '%q ' "$PYTHON" -m s2h.text.pipeline "$1" "${common[@]}" "${@:2}"
    printf '\n'
    "$PYTHON" -m s2h.text.pipeline "$1" "${common[@]}" "${@:2}"
}
case "$stage" in
    sweep) exec "$PYTHON" -m s2h.text.sweep --model "$MODEL" --data-root "$DATA_ROOT" \
        --run-dir "$RUN_DIR" --max-new-tokens "$MAX_NEW_TOKENS" --limit "$LIMIT" "$@" ;;
    preflight) run preflight "$@" ;;
    extract) run extract "$@" ;;
    vectors) run vectors "$@" ;;
    infer) run infer "$@" ;;
    asr) export RUN_DIR BETA PYTHON; exec bash s2h/text/run_asr.sh "$@" ;;
    bsu) export RUN_DIR BETA PYTHON; exec bash s2h/text/run_bsu.sh "$@" ;;
    all) run preflight "$@"; run extract "$@"; run infer "$@" ;;
    *) echo "Unknown stage: $stage" >&2; exit 2 ;;
esac
