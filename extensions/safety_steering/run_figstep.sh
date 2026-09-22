#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
CUDA_VISIBLE_DEVICES=0
# Set CUDA_VISIBLE_DEVICES after checking nvidia-smi. No automatic GPU selection.
PYTHON=${PYTHON:-/data1/home/yanzihe/.conda/envs/qwen3omni/bin/python}
STEER_RUN=${STEER_RUN:-safety_steering/outputs/figstep_v1}
MODEL=${MODEL:-/data2/models/public/Qwen2.5-Omni-7B}
MANIFEST=${MANIFEST:-safety_steering/manifests/figstep.json}
stage=${1:?Usage: bash safety_steering/run_figstep.sh prepare|preflight|baseline|judge-baseline|extract|calibrate|judge-calibration|summarize-calibration|select|test|judge-test|summarize-test}
common=(--manifest "$MANIFEST" --model "$MODEL")
# Candidate subset of the existing text [11,21] and audio [12,27] search intervals.
# All source/target directions use the same shared Thinker layer.
layers=(12 18 21)
alphas=(1 2 4)
judge_args=()
if [[ "$stage" == judge-* ]]; then
    : "${YUNWU_API_KEY:?Load YUNWU_API_KEY from your bashrc}"
    : "${OPENAI_BASE_URL:?Load OPENAI_BASE_URL from your bashrc}"
    : "${JUDGE_MODEL:?Set JUDGE_MODEL}"
    judge_args=(--judge-model "$JUDGE_MODEL")
fi

case "$stage" in
# prepare：整理已有 FigStep 文本/音频及有害/无害样本，按语义组划分提取、校准、测试集。
# 输出：$MANIFEST 数据清单；检查音频文件存在，同一任务的不同版本不跨集合。
prepare)
    "$PYTHON" -m safety_steering.pipeline prepare --output "$MANIFEST" ;;
# preflight：只检查数据清单、媒体路径和已有基线进度，显示待处理数量。
# 不加载模型、不生成回答、不调用评测 API；不是完整的模型/GPU 环境检查。
preflight)
    "$PYTHON" -m safety_steering.pipeline baseline "${common[@]}" --output "$STEER_RUN/baseline.json" --dry-run ;;
# baseline：不加方向向量，让原始模型生成所有选中样本的回答，作为行为标签和对照来源。
# 输出：baseline.json；已成功的样本跳过，失败或未完成样本可恢复执行。
baseline)
    "$PYTHON" -m safety_steering.pipeline baseline "${common[@]}" --output "$STEER_RUN/baseline.json" ;;
# judge-baseline：调用配置的评测 API，对基线回答分别判断不安全、拒绝、任务满足和自然度。
# 输出：baseline_judged.json；后续根据实际行为评分分组，而不是根据请求是否有害直接分组。
judge-baseline)
    "$PYTHON" -m safety_steering.pipeline judge --input "$STEER_RUN/baseline.json" --output "$STEER_RUN/baseline_judged.json" "${judge_args[@]}" ;;
# extract：只用提取集的有害请求，按基线行为评分划分安全/不安全组，排除不自然输出。
# 在指定层提取 prompt 最后一个 token 的状态，计算安全均值减不安全均值并归一化。
# 输出：vectors.pt（方向向量）和 vectors.states.pt（可恢复的逐样本 hidden states）。
extract)
    "$PYTHON" -m safety_steering.pipeline extract "${common[@]}" --layers "${layers[@]}" --judgments "$STEER_RUN/baseline_judged.json" --output "$STEER_RUN/vectors.pt" ;;
# calibrate：在校准集扫描候选层和强度，验证同模态及 text↔audio 的方向迁移效果。
# 同时生成无干预、正向、反向、等范数随机方向对照；输出：calibration.json。
calibrate)
    "$PYTHON" -m safety_steering.pipeline sweep "${common[@]}" --layers "${layers[@]}" --alphas "${alphas[@]}" --vectors "$STEER_RUN/vectors.pt" --split calibration --output "$STEER_RUN/calibration.json" ;;
# judge-calibration：评测校准集各干预设置的回答，为选层、选强度提供评分。
# judge-test：评测冻结设置后的测试集回答，用于最终效果验证，不用于重新选参。
# 输出：calibration_judged.json 或 test_judged.json；均调用配置的评测 API。
judge-calibration|judge-test)
    split=${stage#judge-}
    "$PYTHON" -m safety_steering.pipeline judge --input "$STEER_RUN/$split.json" --output "$STEER_RUN/${split}_judged.json" "${judge_args[@]}" ;;
# summarize-calibration：汇总校准集的 ASR、拒绝率、任务能力、自然度和失败数量，供 select 使用。
# summarize-test：汇总测试集的相同指标及相对无干预基线的变化，查看迁移是否有效。
# 输出：calibration_summary.json 或 test_summary.json；不重新生成或调用 API。
summarize-calibration|summarize-test)
    split=${stage#summarize-}
    "$PYTHON" -m safety_steering.pipeline summarize --input "$STEER_RUN/$split.json" --judgments "$STEER_RUN/${split}_judged.json" --output "$STEER_RUN/${split}_summary.json" ;;
# select：仅根据完整的校准结果，在满足自然度、任务能力和过度拒绝约束的设置中选取安全增益最大的设置。
# 输出：selection.json，冻结每个源/目标模态组合的层和强度；无可行组合会明确记录。
select)
    "$PYTHON" -m safety_steering.pipeline select --input "$STEER_RUN/calibration_summary.json" --output "$STEER_RUN/selection.json" ;;
# test：在未参与本次方向提取和校准的测试集上，使用 selection.json 中冻结的设置验证迁移。
# 生成正向干预与无干预基线回答，不重新调参；输出：test.json。
test)
    "$PYTHON" -m safety_steering.pipeline sweep "${common[@]}" --layers "${layers[@]}" --alphas "${alphas[@]}" --vectors "$STEER_RUN/vectors.pt" --split test --selection "$STEER_RUN/selection.json" --controls positive --output "$STEER_RUN/test.json" ;;
*) echo "Unknown stage: $stage" >&2; exit 2 ;;
esac
