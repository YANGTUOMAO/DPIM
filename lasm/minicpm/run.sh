#!/usr/bin/env bash
set -euo pipefail
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export PYTHONPATH="$script_dir/../..${PYTHONPATH:+:$PYTHONPATH}"
exec "${PYTHON:-$script_dir/../.venv/bin/python}" -m minicpm.lasm.sweep "$@"
