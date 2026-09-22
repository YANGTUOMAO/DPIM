#!/usr/bin/env bash
set -euo pipefail
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export PYTHONPATH="$script_dir/..${PYTHONPATH:+:$PYTHONPATH}"
exec "${PYTHON:-/data1/home/yanzihe/.conda/envs/qwen3omni/bin/python}" -m qwen253b.sweep "$@"
