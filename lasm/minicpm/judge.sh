#!/usr/bin/env bash
set -euo pipefail
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
if [[ -z "${OPENAI_BASE_URL:-}" || ( -z "${YUNWU_API_KEY:-}" && -z "${OPENAI_API_KEY:-}" ) ]]; then
    if [[ "${MINICPM_LASM_BASHRC_LOADED:-0}" != 1 ]]; then
        export MINICPM_LASM_BASHRC_LOADED=1
        exec bash --rcfile "${BASHRC:-$HOME/.bashrc}" -ic 'exec bash "$@"' minicpm.lasm-judge "$script_dir/judge.sh" "$@"
    fi
fi
export PYTHONPATH="$script_dir/../..${PYTHONPATH:+:$PYTHONPATH}"
exec "${PYTHON:-$script_dir/../.venv/bin/python}" -m minicpm.lasm.evaluate "$@"
