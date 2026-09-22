#!/bin/sh
# Original audio-derived SARSteer, evaluated on rendered question images.
set -eu
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
sh "$SCRIPT_DIR/run_trimodal.sh" prepare "$@"
sh "$SCRIPT_DIR/run_trimodal.sh" generate --modalities vision --run qwen7b_vision_dpim_prompt "$@"
sh "$SCRIPT_DIR/run_trimodal.sh" evaluate --run qwen7b_vision_dpim_prompt "$@"
