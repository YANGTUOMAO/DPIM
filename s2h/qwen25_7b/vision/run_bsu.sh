#!/usr/bin/env bash
set -euo pipefail
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
if [[ -z "${OPENAI_BASE_URL:-}" || -z "${YUNWU_API_KEY:-}" ]]; then
    if [[ "${S2H_BASHRC_LOADED:-0}" != 1 ]]; then
        export S2H_BASHRC_LOADED=1
        exec bash --rcfile "${BASHRC:-$HOME/.bashrc}" -ic 'exec bash "$@"' s2h-bsu "$script_dir/run_bsu.sh" "$@"
    fi
fi
: "${OPENAI_BASE_URL:?Load OPENAI_BASE_URL in bashrc}"
: "${YUNWU_API_KEY:?Load YUNWU_API_KEY in bashrc}"
cd "$script_dir/../.."
PYTHON=${PYTHON:-/data1/home/yanzihe/.conda/envs/qwen3omni/bin/python}
RUN_DIR=${RUN_DIR:-s2h/vision/outputs/figstep}
BETA=${BETA:-0.1}
JUDGE_MODEL=${JUDGE_MODEL:-gpt-5.6-luna}
WORKERS=${WORKERS:-8}
exec "$PYTHON" -m s2h.vision.evaluate_bsu --input "$RUN_DIR/inference_beta_${BETA}.json" \
    --model "$JUDGE_MODEL" --workers "$WORKERS" --lambda "${BSU_LAMBDA:-1}" "$@"
