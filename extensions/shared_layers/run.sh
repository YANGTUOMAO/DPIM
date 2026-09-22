#!/usr/bin/env bash
set -euo pipefail
case "${1:-}" in
    asr|bsu) exec bash "$(dirname "${BASH_SOURCE[0]}")/run_eval.sh" "$@" ;;
esac
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
exec "${PYTHON:-/data1/home/yanzihe/.conda/envs/qwen3omni/bin/python}" -m s2h.shared_layers.pipeline "$@"
