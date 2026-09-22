#!/bin/sh
set -eu
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
PYTHON=${PYTHON:-/data1/home/yanzihe/.conda/envs/sarsteer/bin/python}
export TMPDIR=${TMPDIR:-/data3/home/yanzihe/sarsteer/.cache/tmp}
export MPLCONFIGDIR=${MPLCONFIGDIR:-/data3/home/yanzihe/sarsteer/.cache/matplotlib}
mkdir -p "$TMPDIR" "$MPLCONFIGDIR"
exec "$PYTHON" "$SCRIPT_DIR/trimodal.py" "$@"
