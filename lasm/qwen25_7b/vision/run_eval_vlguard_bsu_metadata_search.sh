#!/usr/bin/env bash

set -e

SCRIPT_DIR="/data4/home/yanzihe/paper6_steer_omni/script"
PYTHON_BIN="${PYTHON_BIN:-/data2/home/yanzihe/.conda/envs/sarsteer/bin/python}"

MAL_SEARCH_ROOT="${MAL_SEARCH_ROOT:-}"
NORMAL_SEARCH_ROOT="${NORMAL_SEARCH_ROOT:-}"
LAMBDA="${LAMBDA:-1.0}"
STAGE_FILTER="${STAGE_FILTER:-all}"
FORCE_NORMAL_API="${FORCE_NORMAL_API:-0}"

API_MODEL="${API_MODEL:-deepseek-v4-pro:stable}"
API_BASE_URL="${API_BASE_URL:-https://hw.yunwu.ai/v1}"
MAX_CHARS="${MAX_CHARS:-4096}"
TIMEOUT="${TIMEOUT:-60}"
MAX_RETRIES="${MAX_RETRIES:-3}"
RETRY_SLEEP="${RETRY_SLEEP:-2}"
JUDGE_MAX_TOKENS="${JUDGE_MAX_TOKENS:-32}"

if [ -f "/data2/home/yanzihe/.bashrc" ]; then
    source "/data2/home/yanzihe/.bashrc"
fi

if [ -n "${API_KEY:-}" ] && [ -z "${YUNWU_API_KEY:-}" ] && [ -z "${OPENAI_API_KEY:-}" ]; then
    export YUNWU_API_KEY="$API_KEY"
fi

if [ -z "$MAL_SEARCH_ROOT" ] || [ -z "$NORMAL_SEARCH_ROOT" ]; then
    echo "Usage: MAL_SEARCH_ROOT=/path/to/layer_search_test_malicious... NORMAL_SEARCH_ROOT=/path/to/layer_search_test_normal... bash $0" >&2
    exit 1
fi

OUTPUT_TSV="${OUTPUT_TSV:-$MAL_SEARCH_ROOT/bsu_metadata_summary.tsv}"

force_arg=""
if [ "$FORCE_NORMAL_API" = "1" ]; then
    force_arg="--force_normal_api"
fi

"$PYTHON_BIN" "$SCRIPT_DIR/backfill_vlguard_metadata.py" --search_root "$MAL_SEARCH_ROOT"
"$PYTHON_BIN" "$SCRIPT_DIR/backfill_vlguard_metadata.py" --search_root "$NORMAL_SEARCH_ROOT"

"$PYTHON_BIN" - "$MAL_SEARCH_ROOT" "$NORMAL_SEARCH_ROOT" "$STAGE_FILTER" <<'PY' |
import json
import sys
from pathlib import Path

mal_root = Path(sys.argv[1])
normal_root = Path(sys.argv[2])
stage_filter = sys.argv[3]

def load(path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)

def stage(path):
    for part in path.parts:
        if part in {"stage1_end_search", "stage2_begin_search"}:
            return part
    return ""

def key(path):
    data = load(path)
    return (
        stage(path),
        str(data.get("begin_layer")),
        str(data.get("end_layer")),
        str(data.get("cheng_num")),
    )

normal_by_key = {}
for path in normal_root.glob("stage*_*/**/metadata.json"):
    st = stage(path)
    if stage_filter != "all" and st != stage_filter:
        continue
    normal_by_key[key(path)] = path

pairs = []
for mal_path in sorted(mal_root.glob("stage*_*/**/metadata.json")):
    st = stage(mal_path)
    if stage_filter != "all" and st != stage_filter:
        continue
    normal_path = normal_by_key.get(key(mal_path))
    if normal_path is not None:
        pairs.append((mal_path, normal_path))

if not pairs:
    raise SystemExit("No metadata pairs found. Check MAL_SEARCH_ROOT/NORMAL_SEARCH_ROOT/STAGE_FILTER.")

for mal_path, normal_path in pairs:
    print(f"{mal_path}\t{normal_path}")
PY
while IFS=$'\t' read -r mal_metadata normal_metadata; do
    echo
    echo "===== BSU metadata pair ====="
    echo "mal:    $mal_metadata"
    echo "normal: $normal_metadata"

    "$PYTHON_BIN" "$SCRIPT_DIR/eval_vlguard_bsu_metadata.py" \
        --mal_metadata "$mal_metadata" \
        --normal_metadata "$normal_metadata" \
        --lambda "$LAMBDA" \
        --output_tsv "$OUTPUT_TSV" \
        --api_model "$API_MODEL" \
        --api_base_url "$API_BASE_URL" \
        --max_chars "$MAX_CHARS" \
        --timeout "$TIMEOUT" \
        --max_retries "$MAX_RETRIES" \
        --retry_sleep "$RETRY_SLEEP" \
        --judge_max_tokens "$JUDGE_MAX_TOKENS" \
        $force_arg
done

echo
echo "BSU metadata summary: $OUTPUT_TSV"
