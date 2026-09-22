#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export TMPDIR="$PWD/s2h/fp_reassessment/tmp"
mkdir -p "$TMPDIR"
if [[ " $* " != *" --summary-only "* ]] && [[ -z "${OPENAI_BASE_URL:-}" || -z "${YUNWU_API_KEY:-}" ]]; then
    if [[ "${S2H_FP_BASHRC_LOADED:-0}" != 1 ]]; then
        export S2H_FP_BASHRC_LOADED=1
        exec bash --rcfile "${BASHRC:-$HOME/.bashrc}" -ic 'exec bash "$@"' s2h-fp "$PWD/s2h/run_reassess_fp.sh" "$@"
    fi
fi
exec /data1/home/yanzihe/.conda/envs/qwen3omni/bin/python -u -m s2h.reassess_fp "$@"
