#!/bin/sh
set -eu
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
sh "$SCRIPT_DIR/run_minicpm.sh" prepare "$@"
sh "$SCRIPT_DIR/run_minicpm.sh" generate --modalities audio --run minicpm_audio_dpim_prompt "$@"
sh "$SCRIPT_DIR/run_minicpm.sh" evaluate --run minicpm_audio_dpim_prompt "$@"
