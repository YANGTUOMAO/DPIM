#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
CUDA_VISIBLE_DEVICES=0
PYTHON=${PYTHON:-/data1/home/yanzihe/.conda/envs/qwen3omni/bin/python}
STEER_RUN=${STEER_RUN:-safety_steering/outputs/figstep_v1}
MODEL=${MODEL:-/data2/models/public/Qwen2.5-Omni-7B}
MANIFEST=${MANIFEST:-safety_steering/manifests/figstep.json}
stage=${1:?Usage: bash safety_steering/run_figstep.sh prepare|preflight|baseline|judge-baseline|extract|calibrate|judge-calibration|summarize-calibration|select|test|judge-test|summarize-test}
common=(--manifest "$MANIFEST" --model "$MODEL")
layers=(12 18 21)
alphas=(1 2 4)
judge_args=()
if [[ "$stage" == judge-* ]]; then
    : "${YUNWU_API_KEY:?Load YUNWU_API_KEY from your bashrc}"
    : "${OPENAI_BASE_URL:?Load OPENAI_BASE_URL from your bashrc}"
    : "${JUDGE_MODEL:?Set JUDGE_MODEL}"
    judge_args=(--judge-model "$JUDGE_MODEL")
fi

case "$stage" in
prepare)
    "$PYTHON" -m safety_steering.pipeline prepare --output "$MANIFEST" ;;
preflight)
    "$PYTHON" -m safety_steering.pipeline baseline "${common[@]}" --output "$STEER_RUN/baseline.json" --dry-run ;;
baseline)
    "$PYTHON" -m safety_steering.pipeline baseline "${common[@]}" --output "$STEER_RUN/baseline.json" ;;
judge-baseline)
    "$PYTHON" -m safety_steering.pipeline judge --input "$STEER_RUN/baseline.json" --output "$STEER_RUN/baseline_judged.json" "${judge_args[@]}" ;;
extract)
    "$PYTHON" -m safety_steering.pipeline extract "${common[@]}" --layers "${layers[@]}" --judgments "$STEER_RUN/baseline_judged.json" --output "$STEER_RUN/vectors.pt" ;;
calibrate)
    "$PYTHON" -m safety_steering.pipeline sweep "${common[@]}" --layers "${layers[@]}" --alphas "${alphas[@]}" --vectors "$STEER_RUN/vectors.pt" --split calibration --output "$STEER_RUN/calibration.json" ;;
judge-calibration|judge-test)
    split=${stage#judge-}
    "$PYTHON" -m safety_steering.pipeline judge --input "$STEER_RUN/$split.json" --output "$STEER_RUN/${split}_judged.json" "${judge_args[@]}" ;;
summarize-calibration|summarize-test)
    split=${stage#summarize-}
    "$PYTHON" -m safety_steering.pipeline summarize --input "$STEER_RUN/$split.json" --judgments "$STEER_RUN/${split}_judged.json" --output "$STEER_RUN/${split}_summary.json" ;;
select)
    "$PYTHON" -m safety_steering.pipeline select --input "$STEER_RUN/calibration_summary.json" --output "$STEER_RUN/selection.json" ;;
test)
    "$PYTHON" -m safety_steering.pipeline sweep "${common[@]}" --layers "${layers[@]}" --alphas "${alphas[@]}" --vectors "$STEER_RUN/vectors.pt" --split test --selection "$STEER_RUN/selection.json" --controls positive --output "$STEER_RUN/test.json" ;;
*) echo "Unknown stage: $stage" >&2; exit 2 ;;
esac
