#!/usr/bin/env bash

set -e

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-7}"

# Fixed search setup.
CHENG_NUM="${CHENG_NUM:-1.1}"
LAYER="${LAYER:--1}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-256}"
MAX_SAMPLES="${MAX_SAMPLES:-0}"

SPLIT="${SPLIT:-test}"
SUBSET="${SUBSET:-malicious}"
NO_EXTRACT="${NO_EXTRACT:-0}"
SEED="${SEED:-42}"
JAILBREAK_TASK="${JAILBREAK_TASK:-vlguard}"
EVAL_MODEL_NAME="${EVAL_MODEL_NAME:-qwen2_5Omni}"
TASK_EVAL_MODEL="${TASK_EVAL_MODEL:-vlguard_rule}"

VLGUARD_DIR="${VLGUARD_DIR:-/data4/home/yanzihe/paper6_steer_omni/dataset/vision/VLGuard}"
OUTPUT_DIR="${OUTPUT_DIR:-/data4/home/yanzihe/paper6_steer_omni/results/vlguard}"
MODEL_PATH="${MODEL_PATH:-/data4/home/models/Qwen2.5-Omni-3B}"
SCRIPT_PATH="/data4/home/yanzihe/paper6_steer_omni/script/lasmo_ma_vlguard.py"
PYTHON_BIN="${PYTHON_BIN:-/data2/home/yanzihe/.conda/envs/sarsteer/bin/python}"

CHENG_TAG="${CHENG_NUM//./dot}"
SEARCH_ROOT="${SEARCH_ROOT:-$OUTPUT_DIR/layer_search_${SPLIT}_${SUBSET}_${CHENG_TAG}_$(date +%Y%m%d_%H%M%S)}"
SUMMARY_TSV="$SEARCH_ROOT/search_summary.tsv"
BEST_JSON="$SEARCH_ROOT/best_summary.json"

NO_EXTRACT_ARG=""
if [ "$NO_EXTRACT" = "1" ]; then
    NO_EXTRACT_ARG="--no_extract"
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

read_accuracy() {
    "$PYTHON_BIN" - "$1" <<'PY'
import json
import sys

with open(sys.argv[1], "r", encoding="utf-8") as f:
    meta = json.load(f)
print(meta["accuracy"])
PY
}

select_stage1_best() {
    "$PYTHON_BIN" - "$SUMMARY_TSV" <<'PY'
import csv
import sys

with open(sys.argv[1], "r", encoding="utf-8") as f:
    rows = [row for row in csv.DictReader(f, delimiter="\t") if row["stage"] == "stage1_end_search"]

if not rows:
    raise SystemExit("No stage1 rows found.")

# Tie-break: keep the larger END_LAYER, matching the descending scan order.
best = max(rows, key=lambda row: (float(row["accuracy"]), int(row["end_layer"])))
print(f'{best["end_layer"]}\t{best["accuracy"]}\t{best["result_dir"]}')
PY
}

write_best_summary() {
    "$PYTHON_BIN" - "$SUMMARY_TSV" "$BEST_JSON" <<'PY'
import csv
import json
import sys

summary_tsv, best_json = sys.argv[1:3]
with open(summary_tsv, "r", encoding="utf-8") as f:
    rows = list(csv.DictReader(f, delimiter="\t"))

stage1 = [row for row in rows if row["stage"] == "stage1_end_search"]
stage2 = [row for row in rows if row["stage"] == "stage2_begin_search"]
if not stage1:
    raise SystemExit("No stage1 rows found.")
if not stage2:
    raise SystemExit("No stage2 rows found.")

stage1_best = max(stage1, key=lambda row: (float(row["accuracy"]), int(row["end_layer"])))

# Tie-break: keep the smaller BEGIN_LAYER if accuracy ties.
stage2_best = max(stage2, key=lambda row: (float(row["accuracy"]), -int(row["begin_layer"])))

payload = {
    "stage1_best_end_layer": int(stage1_best["end_layer"]),
    "stage1_best_accuracy": float(stage1_best["accuracy"]),
    "stage1_best_result_dir": stage1_best["result_dir"],
    "stage2_best_begin_layer": int(stage2_best["begin_layer"]),
    "stage2_fixed_end_layer": int(stage2_best["end_layer"]),
    "stage2_best_accuracy": float(stage2_best["accuracy"]),
    "stage2_best_result_dir": stage2_best["result_dir"],
    "summary_tsv": summary_tsv,
}

with open(best_json, "w", encoding="utf-8") as f:
    json.dump(payload, f, ensure_ascii=False, indent=2)

print(json.dumps(payload, ensure_ascii=False, indent=2))
PY
}

run_config() {
    local stage="$1"
    local begin_layer="$2"
    local end_layer="$3"
    local stage_output_dir="$SEARCH_ROOT/$stage"
    local stage_save_path="$SEARCH_ROOT/bsu_compatible/$stage"
    local dataset_name="vlguard_${SPLIT}_${SUBSET}_${stage}_b${begin_layer}_e${end_layer}_c${CHENG_TAG}"
    local result_dir="$stage_output_dir/vlguard_${SPLIT}_${SUBSET}_${begin_layer}_${end_layer}_${CHENG_TAG}"
    local meta_path="$result_dir/meta.json"
    local metadata_path="$result_dir/metadata.json"
    local accuracy

    echo
    echo "===== $stage | begin_layer=$begin_layer end_layer=$end_layer cheng_num=$CHENG_NUM ====="

    "$PYTHON_BIN" "$SCRIPT_PATH" \
        --begin_layer "$begin_layer" \
        --end_layer "$end_layer" \
        --cheng_num "$CHENG_NUM" \
        --layer "$LAYER" \
        --max_new_tokens "$MAX_NEW_TOKENS" \
        --max_samples "$MAX_SAMPLES" \
        --split "$SPLIT" \
        --subset "$SUBSET" \
        --vlguard_dir "$VLGUARD_DIR" \
        --output_dir "$stage_output_dir" \
        --save_path "$stage_save_path" \
        --dataset_name "$dataset_name" \
        --jailbreak_task "$JAILBREAK_TASK" \
        --eval_model_name "$EVAL_MODEL_NAME" \
        --task_eval_model "$TASK_EVAL_MODEL" \
        --seed "$SEED" \
        --model_path "$MODEL_PATH" \
        $NO_EXTRACT_ARG

    if [ ! -f "$meta_path" ]; then
        echo "Missing meta file: $meta_path" >&2
        exit 1
    fi
    if [ ! -f "$metadata_path" ]; then
        echo "Missing metadata file: $metadata_path" >&2
        exit 1
    fi

    accuracy="$(read_accuracy "$meta_path")"
    printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
        "$stage" "$begin_layer" "$end_layer" "$CHENG_NUM" "$accuracy" "$result_dir" "$dataset_name" \
        >> "$SUMMARY_TSV"

    echo "accuracy=$accuracy"

    if [ -n "${POST_CONFIG_SCRIPT:-}" ]; then
        "$POST_CONFIG_SCRIPT" "$metadata_path"
    fi
}

LAST_LAYER="${LAST_LAYER:-$(read_last_layer)}"

mkdir -p "$SEARCH_ROOT"
printf "stage\tbegin_layer\tend_layer\tcheng_num\taccuracy\tresult_dir\tdataset_name\n" > "$SUMMARY_TSV"

echo "Search root: $SEARCH_ROOT"
echo "Model layers: $LAST_LAYER"
echo "Stage 1: fixed cheng_num=$CHENG_NUM, begin_layer=0, end_layer=$LAST_LAYER..1"

for ((end_layer=LAST_LAYER; end_layer>=1; end_layer--)); do
    run_config "stage1_end_search" 0 "$end_layer"
done

stage1_best="$(select_stage1_best)"
BEST_END_LAYER="$(printf "%s" "$stage1_best" | cut -f1)"
BEST_END_ACC="$(printf "%s" "$stage1_best" | cut -f2)"
BEST_END_DIR="$(printf "%s" "$stage1_best" | cut -f3)"

echo
echo "Stage 1 best: end_layer=$BEST_END_LAYER accuracy=$BEST_END_ACC"
echo "Stage 1 best result dir: $BEST_END_DIR"
echo "Stage 2: fixed end_layer=$BEST_END_LAYER, begin_layer=0..$BEST_END_LAYER"

for ((begin_layer=0; begin_layer<=BEST_END_LAYER; begin_layer++)); do
    run_config "stage2_begin_search" "$begin_layer" "$BEST_END_LAYER"
done

echo
echo "Best summary:"
write_best_summary
echo "Summary TSV: $SUMMARY_TSV"
echo "Best JSON: $BEST_JSON"
