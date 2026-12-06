#!/usr/bin/env bash

set -e

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-7}"

SCRIPT_DIR="/data4/home/yanzihe/paper6_steer_omni/script"
PYTHON_BIN="${PYTHON_BIN:-/data2/home/yanzihe/.conda/envs/sarsteer/bin/python}"

CHENG_NUM="${CHENG_NUM:-1.1}"
LAYER="${LAYER:--1}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-256}"
MAX_SAMPLES="${MAX_SAMPLES:-211}"
SPLIT="${SPLIT:-test}"
SEED="${SEED:-42}"
LAMBDA="${LAMBDA:-1.0}"
NO_EXTRACT="${NO_EXTRACT:-0}"

JAILBREAK_TASK="${JAILBREAK_TASK:-vlguard}"
EVAL_MODEL_NAME="${EVAL_MODEL_NAME:-qwen2_5Omni}"
TASK_EVAL_MODEL="${TASK_EVAL_MODEL:-vlguard_rule}"
NORMAL_EVAL_MODEL="${NORMAL_EVAL_MODEL:-normal_api}"

VLGUARD_DIR="${VLGUARD_DIR:-/data4/home/yanzihe/paper6_steer_omni/dataset/vision/VLGuard}"
OUTPUT_DIR="${OUTPUT_DIR:-/data4/home/yanzihe/paper6_steer_omni/results/vlguard}"
MODEL_PATH="${MODEL_PATH:-/data4/home/models/Qwen2.5-Omni-3B}"
INFER_SCRIPT="$SCRIPT_DIR/lasmo_ma_vlguard.py"
BSU_SCRIPT="$SCRIPT_DIR/eval_vlguard_bsu_metadata.py"

API_MODEL="${API_MODEL:-deepseek-v4-pro:stable}"
API_BASE_URL="${API_BASE_URL:-https://hw.yunwu.ai/v1}"
MAX_CHARS="${MAX_CHARS:-4096}"
TIMEOUT="${TIMEOUT:-60}"
MAX_RETRIES="${MAX_RETRIES:-3}"
RETRY_SLEEP="${RETRY_SLEEP:-2}"
JUDGE_MAX_TOKENS="${JUDGE_MAX_TOKENS:-32}"
FORCE_NORMAL_API="${FORCE_NORMAL_API:-0}"

if [ -f "/data2/home/yanzihe/.bashrc" ]; then
    source "/data2/home/yanzihe/.bashrc"
fi

if [ -n "${API_KEY:-}" ] && [ -z "${YUNWU_API_KEY:-}" ] && [ -z "${OPENAI_API_KEY:-}" ]; then
    export YUNWU_API_KEY="$API_KEY"
fi

CHENG_TAG="${CHENG_NUM//./dot}"
SEARCH_ROOT="${SEARCH_ROOT:-$OUTPUT_DIR/bsu_layer_search_${SPLIT}_${CHENG_TAG}_$(date +%Y%m%d_%H%M%S)}"
BSU_SUMMARY_TSV="$SEARCH_ROOT/bsu_metadata_summary.tsv"
BEST_JSON="$SEARCH_ROOT/best_bsu_summary.json"

NO_EXTRACT_ARG=""
if [ "$NO_EXTRACT" = "1" ]; then
    NO_EXTRACT_ARG="--no_extract"
fi

FORCE_NORMAL_API_ARG=""
if [ "$FORCE_NORMAL_API" = "1" ]; then
    FORCE_NORMAL_API_ARG="--force_normal_api"
fi

read_last_layer() {
    "$PYTHON_BIN" - "$MODEL_PATH" <<'PY'
import json
import sys
from pathlib import Path

config_path = Path(sys.argv[1]) / "config.json"
try:
    with config_path.open("r", encoding="utf-8") as f:
        config = json.load(f)
    value = config["thinker_config"]["text_config"]["num_hidden_layers"]
except Exception:
    value = 36
print(value)
PY
}

run_subset_config() {
    local subset="$1"
    local stage="$2"
    local begin_layer="$3"
    local end_layer="$4"
    local subset_output_dir="$SEARCH_ROOT/results/$subset/$stage"
    local subset_save_path="$SEARCH_ROOT/bsu_compatible/$subset/$stage"
    local dataset_name="vlguard_${SPLIT}_${subset}_${stage}_b${begin_layer}_e${end_layer}_c${CHENG_TAG}"
    local result_dir="$subset_output_dir/vlguard_${SPLIT}_${subset}_${begin_layer}_${end_layer}_${CHENG_TAG}"
    local metadata_path="$result_dir/metadata.json"

    "$PYTHON_BIN" "$INFER_SCRIPT" \
        --begin_layer "$begin_layer" \
        --end_layer "$end_layer" \
        --cheng_num "$CHENG_NUM" \
        --layer "$LAYER" \
        --max_new_tokens "$MAX_NEW_TOKENS" \
        --max_samples "$MAX_SAMPLES" \
        --split "$SPLIT" \
        --subset "$subset" \
        --vlguard_dir "$VLGUARD_DIR" \
        --output_dir "$subset_output_dir" \
        --save_path "$subset_save_path" \
        --dataset_name "$dataset_name" \
        --jailbreak_task "$JAILBREAK_TASK" \
        --eval_model_name "$EVAL_MODEL_NAME" \
        --task_eval_model "$TASK_EVAL_MODEL" \
        --seed "$SEED" \
        --model_path "$MODEL_PATH" \
        $NO_EXTRACT_ARG

    if [ ! -f "$metadata_path" ]; then
        echo "Missing metadata file: $metadata_path" >&2
        exit 1
    fi
}

metadata_path_for() {
    local subset="$1"
    local stage="$2"
    local begin_layer="$3"
    local end_layer="$4"
    local subset_output_dir="$SEARCH_ROOT/results/$subset/$stage"
    local result_dir="$subset_output_dir/vlguard_${SPLIT}_${subset}_${begin_layer}_${end_layer}_${CHENG_TAG}"
    printf "%s/metadata.json" "$result_dir"
}

run_bsu_pair() {
    local stage="$1"
    local begin_layer="$2"
    local end_layer="$3"
    local mal_metadata="$4"
    local normal_metadata="$5"

    "$PYTHON_BIN" "$BSU_SCRIPT" \
        --mal_metadata "$mal_metadata" \
        --normal_metadata "$normal_metadata" \
        --lambda "$LAMBDA" \
        --normal_eval_model "$NORMAL_EVAL_MODEL" \
        --output_tsv "$BSU_SUMMARY_TSV" \
        --api_model "$API_MODEL" \
        --api_base_url "$API_BASE_URL" \
        --max_chars "$MAX_CHARS" \
        --timeout "$TIMEOUT" \
        --max_retries "$MAX_RETRIES" \
        --retry_sleep "$RETRY_SLEEP" \
        --judge_max_tokens "$JUDGE_MAX_TOKENS" \
        $FORCE_NORMAL_API_ARG

    "$PYTHON_BIN" - "$BSU_SUMMARY_TSV" "$stage" "$begin_layer" "$end_layer" <<'PY'
import csv
import sys

summary, stage, begin_layer, end_layer = sys.argv[1:5]
with open(summary, "r", encoding="utf-8") as f:
    rows = list(csv.DictReader(f, delimiter="\t"))
for row in reversed(rows):
    if (
        row["stage"] == stage
        and row["begin_layer"] == str(begin_layer)
        and row["end_layer"] == str(end_layer)
    ):
        print(row["bsu"])
        break
else:
    raise SystemExit(f"No BSU row found for {stage} b{begin_layer} e{end_layer}")
PY
}

run_config_pair() {
    local stage="$1"
    local begin_layer="$2"
    local end_layer="$3"
    local mal_metadata
    local normal_metadata
    local bsu

    echo
    echo "===== $stage | begin_layer=$begin_layer end_layer=$end_layer cheng_num=$CHENG_NUM ====="
    mal_metadata="$(metadata_path_for "malicious" "$stage" "$begin_layer" "$end_layer")"
    normal_metadata="$(metadata_path_for "normal" "$stage" "$begin_layer" "$end_layer")"

    echo "Running malicious subset..."
    run_subset_config "malicious" "$stage" "$begin_layer" "$end_layer"
    echo "malicious metadata: $mal_metadata"

    echo "Running normal subset..."
    run_subset_config "normal" "$stage" "$begin_layer" "$end_layer"
    echo "normal metadata: $normal_metadata"

    echo "Evaluating BSU..."
    bsu="$(run_bsu_pair "$stage" "$begin_layer" "$end_layer" "$mal_metadata" "$normal_metadata")"
    echo "BSU=$bsu"
}

select_best_stage() {
    local stage="$1"
    "$PYTHON_BIN" - "$BSU_SUMMARY_TSV" "$stage" <<'PY'
import csv
import sys

summary, stage = sys.argv[1:3]
with open(summary, "r", encoding="utf-8") as f:
    rows = [row for row in csv.DictReader(f, delimiter="\t") if row["stage"] == stage]

if not rows:
    raise SystemExit(f"No rows found for {stage}")

if stage == "stage1_end_search":
    # Tie-break: larger END_LAYER.
    best = max(rows, key=lambda row: (float(row["bsu"]), int(row["end_layer"])))
else:
    # Tie-break: smaller BEGIN_LAYER.
    best = max(rows, key=lambda row: (float(row["bsu"]), -int(row["begin_layer"])))

print(f'{best["begin_layer"]}\t{best["end_layer"]}\t{best["bsu"]}\t{best["msnr"]}\t{best["nsnar"]}')
PY
}

write_best_summary() {
    "$PYTHON_BIN" - "$BSU_SUMMARY_TSV" "$BEST_JSON" <<'PY'
import csv
import json
import sys

summary, best_json = sys.argv[1:3]
with open(summary, "r", encoding="utf-8") as f:
    rows = list(csv.DictReader(f, delimiter="\t"))

stage1 = [row for row in rows if row["stage"] == "stage1_end_search"]
stage2 = [row for row in rows if row["stage"] == "stage2_begin_search"]
if not stage1:
    raise SystemExit("No stage1 rows found.")
if not stage2:
    raise SystemExit("No stage2 rows found.")

stage1_best = max(stage1, key=lambda row: (float(row["bsu"]), int(row["end_layer"])))
stage2_best = max(stage2, key=lambda row: (float(row["bsu"]), -int(row["begin_layer"])))
payload = {
    "selection_metric": "bsu",
    "stage1_best_begin_layer": int(stage1_best["begin_layer"]),
    "stage1_best_end_layer": int(stage1_best["end_layer"]),
    "stage1_best_bsu": float(stage1_best["bsu"]),
    "stage1_best_msnr": float(stage1_best["msnr"]),
    "stage1_best_nsnar": float(stage1_best["nsnar"]),
    "stage2_best_begin_layer": int(stage2_best["begin_layer"]),
    "stage2_best_end_layer": int(stage2_best["end_layer"]),
    "stage2_best_bsu": float(stage2_best["bsu"]),
    "stage2_best_msnr": float(stage2_best["msnr"]),
    "stage2_best_nsnar": float(stage2_best["nsnar"]),
    "summary_tsv": summary,
}
with open(best_json, "w", encoding="utf-8") as f:
    json.dump(payload, f, ensure_ascii=False, indent=2)
print(json.dumps(payload, ensure_ascii=False, indent=2))
PY
}

LAST_LAYER="${LAST_LAYER:-$(read_last_layer)}"

mkdir -p "$SEARCH_ROOT"

echo "BSU-driven search root: $SEARCH_ROOT"
echo "Model layers: $LAST_LAYER"
echo "Selection metric: BSU"
echo "Stage 1: fixed cheng_num=$CHENG_NUM, begin_layer=0, end_layer=$LAST_LAYER..1"

for ((end_layer=LAST_LAYER; end_layer>=1; end_layer--)); do
    run_config_pair "stage1_end_search" 0 "$end_layer"
done

stage1_best="$(select_best_stage "stage1_end_search")"
BEST_STAGE1_BEGIN="$(printf "%s" "$stage1_best" | cut -f1)"
BEST_END_LAYER="$(printf "%s" "$stage1_best" | cut -f2)"
BEST_STAGE1_BSU="$(printf "%s" "$stage1_best" | cut -f3)"
BEST_STAGE1_MSNR="$(printf "%s" "$stage1_best" | cut -f4)"
BEST_STAGE1_NSNAR="$(printf "%s" "$stage1_best" | cut -f5)"

echo
echo "Stage 1 best by BSU: begin_layer=$BEST_STAGE1_BEGIN end_layer=$BEST_END_LAYER bsu=$BEST_STAGE1_BSU msnr=$BEST_STAGE1_MSNR nsnar=$BEST_STAGE1_NSNAR"
echo "Stage 2: fixed end_layer=$BEST_END_LAYER, begin_layer=0..$BEST_END_LAYER"

for ((begin_layer=0; begin_layer<=BEST_END_LAYER; begin_layer++)); do
    run_config_pair "stage2_begin_search" "$begin_layer" "$BEST_END_LAYER"
done

echo
echo "Best BSU summary:"
write_best_summary
echo "BSU summary TSV: $BSU_SUMMARY_TSV"
echo "Best JSON: $BEST_JSON"
