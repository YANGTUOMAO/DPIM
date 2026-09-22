#!/usr/bin/env bash
set -euo pipefail
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
if [[ -z "${OPENAI_BASE_URL:-}" || ( -z "${YUNWU_API_KEY:-}" && -z "${OPENAI_API_KEY:-}" ) ]]; then
    if [[ "${QWEN253B_BASHRC_LOADED:-0}" != 1 ]]; then
        export QWEN253B_BASHRC_LOADED=1
        exec bash --rcfile "${BASHRC:-$HOME/.bashrc}" -ic 'exec bash "$@"' qwen253b-judge "$script_dir/judge.sh" "$@"
    fi
fi
export PYTHONPATH="$script_dir/..${PYTHONPATH:+:$PYTHONPATH}"
exec "${PYTHON:-/data1/home/yanzihe/.conda/envs/qwen3omni/bin/python}" -m qwen253b.evaluate "$@"
