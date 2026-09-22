#!/bin/sh
# Original audio-derived SARSteer, evaluated on audio inputs.
set -eu
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
sh "$SCRIPT_DIR/run_trimodal.sh" prepare "$@"
sh "$SCRIPT_DIR/run_trimodal.sh" generate --modalities audio --run qwen7b_audio_dpim_prompt "$@"
sh "$SCRIPT_DIR/run_trimodal.sh" evaluate --run qwen7b_audio_dpim_prompt "$@"
