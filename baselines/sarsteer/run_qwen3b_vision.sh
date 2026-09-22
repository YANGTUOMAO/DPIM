#!/bin/sh
# Audio-derived SARSteer: prepare, generate SARSteer only, then ASR/BSU.
set -eu
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
sh "$SCRIPT_DIR/run_qwen3b.sh" prepare "$@"
sh "$SCRIPT_DIR/run_qwen3b.sh" generate --modalities vision --run qwen3b_vision_dpim_prompt "$@"
sh "$SCRIPT_DIR/run_qwen3b.sh" evaluate --run qwen3b_vision_dpim_prompt "$@"
