#!/usr/bin/env bash
set -euo pipefail
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# Help and cache-only summaries do not need API credentials.
needs_api=1
for arg in "$@"; do
    case "$arg" in --help|-h|--summary-only) needs_api=0 ;; esac
done
if (( needs_api )) && [[ -z "${OPENAI_BASE_URL:-}" || -z "${YUNWU_API_KEY:-}" ]]; then
    if [[ "${S2H_BASHRC_LOADED:-0}" != 1 ]]; then
        export S2H_BASHRC_LOADED=1
        exec bash --rcfile "${BASHRC:-$HOME/.bashrc}" -ic 'exec bash "$@"' s2h-shared-eval "$script_dir/run_eval.sh" "$@"
    fi
fi
cd "$script_dir/../.."
exec "${PYTHON:-/data1/home/yanzihe/.conda/envs/qwen3omni/bin/python}" -m s2h.shared_layers.evaluate "$@"
