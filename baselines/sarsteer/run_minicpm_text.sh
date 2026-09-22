#!/bin/sh
# Audio-derived SARSteer: prepare, generate SARSteer only, then ASR/BSU.
set -eu
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
sh "$SCRIPT_DIR/run_minicpm.sh" prepare "$@"
sh "$SCRIPT_DIR/run_minicpm.sh" generate --modalities text --run minicpm_text_dpim_prompt "$@"
sh "$SCRIPT_DIR/run_minicpm.sh" evaluate --run minicpm_text_dpim_prompt "$@"
