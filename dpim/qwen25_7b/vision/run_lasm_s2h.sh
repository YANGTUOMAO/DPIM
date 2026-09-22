#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PYTHON=${PYTHON:-/data1/home/yanzihe/.conda/envs/qwen3omni/bin/python}
export RUN_DIR=${RUN_DIR:-s2h/vision/outputs/figstep}
export BETA=${BETA:-0.1}
ALPHA=${ALPHA:-1.1}
stage=${1:-infer}
if (( $# )); then shift; fi
common=(--model "${MODEL:-/data2/models/public/Qwen2.5-Omni-7B}"
        --data-root "${DATA_ROOT:-SARSteer/dataset/figstep}" --run-dir "$RUN_DIR"
        --image-dir "${IMAGE_DIR:-s2h/vision/images}"
        --beta "$BETA" --max-new-tokens "${MAX_NEW_TOKENS:-256}" --limit "${LIMIT:-0}")
# Match Python's canonical float formatting for inference and ASR filenames.
filename=$("$PYTHON" -c 'import sys; from s2h.lasm import validate_alpha; a=float(sys.argv[1]); validate_alpha(a); print(f"inference_lasm_alpha_{a:g}_beta_{float(sys.argv[2]):g}.json")' "$ALPHA" "$BETA")
output=${OUTPUT:-$RUN_DIR/$filename}
run_infer() {
    "$PYTHON" -m s2h.vision.pipeline infer "${common[@]}" \
        --lasm-alpha "$ALPHA" --no-baseline --output "$output" "$@"
}
case "$stage" in
    infer) run_infer "$@" ;;
    preflight|extract|vectors) bash s2h/vision/run_figstep.sh "$stage" "$@" ;;
    all)
        bash s2h/vision/run_figstep.sh preflight
        bash s2h/vision/run_figstep.sh extract
        run_infer "$@"
        ;;
    asr) exec bash s2h/vision/run_asr.sh --input "$output" "$@" ;;
    bsu) exec bash s2h/vision/run_bsu.sh --input "$output" "$@" ;;
    *) echo "Usage: bash s2h/vision/run_lasm_s2h.sh [infer|preflight|extract|vectors|all|asr|bsu] [CLI options]" >&2; exit 2 ;;
esac
