#!/usr/bin/env bash
set -euo pipefail
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
exec "${PYTHON:-/data1/home/yanzihe/.conda/envs/qwen3omni/bin/python}" "$script_dir/sweep.py" "$@"
