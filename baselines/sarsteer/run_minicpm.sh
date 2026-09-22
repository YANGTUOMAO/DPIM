#!/bin/sh
set -eu
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
STAGE=${1:?Expected prepare|preflight|generate|evaluate}
shift
export TMPDIR=${TMPDIR:-/data3/home/yanzihe/sarsteer/.cache/tmp}
export MPLCONFIGDIR=${MPLCONFIGDIR:-/data3/home/yanzihe/sarsteer/.cache/matplotlib}
mkdir -p "$TMPDIR" "$MPLCONFIGDIR"
export PYTHON=${PYTHON:-$SCRIPT_DIR/../minicpm/.venv/bin/python}
exec sh "$SCRIPT_DIR/run_trimodal.sh" "$STAGE" --model /data2/models/public/MiniCPM-o-4_5 --output /data3/home/yanzihe/sarsteer --run minicpm_audio_source_dpim_prompt "$@"
