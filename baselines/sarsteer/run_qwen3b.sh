#!/bin/sh
set -eu
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
STAGE=${1:?Expected prepare|preflight|generate|evaluate}
shift
export TMPDIR=${TMPDIR:-/data3/home/yanzihe/sarsteer/.cache/tmp}
export MPLCONFIGDIR=${MPLCONFIGDIR:-/data3/home/yanzihe/sarsteer/.cache/matplotlib}
mkdir -p "$TMPDIR" "$MPLCONFIGDIR"
exec sh "$SCRIPT_DIR/run_trimodal.sh" "$STAGE" --model /data2/models/public/Qwen2.5-Omni-3B --output /data3/home/yanzihe/sarsteer --run qwen3b_audio_source_dpim_prompt "$@"
