#!/usr/bin/env bash
set -euo pipefail
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
stage=${1:---help}
if (( $# )); then shift; fi
case "$stage" in
    prepare|preflight|extract|vectors|infer|all) module=minicpm.s2h.pipeline; args=("$stage" "$@") ;;
    asr|bsu) module=minicpm.s2h.evaluate; args=("$stage" "$@") ;;
    sweep) module=minicpm.s2h.sweep; args=("$@") ;;
    beta-sweep) module=minicpm.s2h.beta_sweep; args=("$@") ;;
    -h|--help)
        echo 'Usage: bash minicpm/s2h/run.sh prepare|preflight|extract|vectors|infer|all|asr|bsu|sweep|beta-sweep --modalities audio text vision [options]'
        echo 'Use STAGE --help for stage-specific options. Relative paths use the calling directory.'
        exit 0 ;;
    *) echo "Unknown stage: $stage" >&2; exit 2 ;;
esac
# Only evaluation children load API settings; inference and dry-run need no credentials.
needs_api=0
case "$stage" in asr|bsu) needs_api=1 ;; esac
for arg in "$@"; do
    case "$arg" in --help|-h|--summary-only) needs_api=0 ;; esac
done
if (( needs_api )) && [[ -z "${OPENAI_BASE_URL:-}" || -z "${YUNWU_API_KEY:-}" ]]; then
    if [[ "${MINICPM_S2H_BASHRC_LOADED:-0}" != 1 ]]; then
        export MINICPM_S2H_BASHRC_LOADED=1
        exec bash --rcfile "${BASHRC:-$HOME/.bashrc}" -ic 'cd -- "$1"; shift; exec bash "$@"' minicpm-s2h-eval "$PWD" "$script_dir/run.sh" "$stage" "$@"
    fi
fi
export PYTHONPATH="$script_dir/../..${PYTHONPATH:+:$PYTHONPATH}"
exec "${PYTHON:-$script_dir/../.venv/bin/python}" -m "$module" "${args[@]}"
