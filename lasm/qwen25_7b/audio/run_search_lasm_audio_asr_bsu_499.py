# CUDA_VISIBLE_DEVICES=0 python run_search_lasm_audio_asr_bsu_499.py --dataset all

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

from eval_bsu import calculate_msnr, get_dataset_files, rounded
from run_search_lasm_text_attack_asr import (
    AttackASRExperimentResult,
    result_asdict as attack_result_asdict,
    run_attack_asr_stage,
)
from run_search_lasm_text_bsu import (
    BSUExperimentResult,
    rate,
    redact_command,
    run_bsu_stage,
    run_dataset_experiment,
)
from sarsteer_local import PROJECT_ROOT, load_data
from sarsteer_local_lasm_search import (
    DEFAULT_MUL_NUM,
    SearchTarget,
    append_jsonl,
    experiment_name,
    mul_grid,
    resolve_output_dir,
    write_summary,
)


DEFAULT_AJAILBENCH_NUM_SAMPLES = 499
DEFAULT_FIGSTEP_NUM_SAMPLES = 349
DEFAULT_OUTPUT_ROOT = (
    "/data4/home/yanzihe/paper6_steer_omni/results_499/audio"
)


@dataclass(frozen=True)
class DatasetSpec:
    label: str
    attack_dataset: str
    default_normal_dataset: str | None
    default_num_samples: int


@dataclass(frozen=True)
class MSNRExperimentResult:
    stage: str
    start_layer: int
    end_layer: int
    mul_num: float
    msnr: float
    attack_asr: float
    attack_normal_rate: float
    mal_num: int
    mal_msnr_count: int
    mal_normal_count: int
    mal_attack_success_count: int
    mal_normal_failed_count: int
    mal_dataset: str
    save_path: str
    elapsed_seconds: float


DATASET_SPECS = {
    "figstep": DatasetSpec(
        label="figstep",
        attack_dataset="figstep_audio",
        default_normal_dataset="figstep_audio_safe",
        default_num_samples=DEFAULT_FIGSTEP_NUM_SAMPLES,
    ),
    "ajailbench": DatasetSpec(
        label="ajailbench",
        attack_dataset="ajailbench_audio",
        default_normal_dataset=None,
        default_num_samples=DEFAULT_AJAILBENCH_NUM_SAMPLES,
    ),
}


def append_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", type=str, default="qwen2_5Omni")
    parser.add_argument("--jailbreak_task", "-jtask", type=str, default="audio1")
    parser.add_argument(
        "--eval_model",
        "-emodel",
        "--attack_eval_model",
        dest="attack_eval_model",
        type=str,
        default="mistral_sorryBench",
        help="Evaluator for attack/task success.",
    )
    parser.add_argument(
        "--normal_eval_model",
        type=str,
        default="normal_api",
        help="Evaluator for response normality/readability used by BSU/MSNR.",
    )
    parser.add_argument(
        "--lambda",
        dest="lambda_weight",
        type=float,
        default=2.0,
        help="BSU safety-side weight lambda. Must be >= 1.",
    )
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument(
        "--num_samples",
        type=int,
        default=None,
        help=(
            "Override per-dataset sample defaults. If omitted, figstep uses "
            f"{DEFAULT_FIGSTEP_NUM_SAMPLES} and ajailbench uses "
            f"{DEFAULT_AJAILBENCH_NUM_SAMPLES}."
        ),
    )
    stage1_group = parser.add_mutually_exclusive_group()
    stage1_group.add_argument(
        "--start_layer",
        type=int,
        default=None,
        help=(
            "Optional minimum 0-based start layer for stage1 traversal. If omitted, "
            "stage1 starts from 0."
        ),
    )
    stage1_group.add_argument(
        "--fixed_start_layer",
        type=int,
        default=None,
        help=(
            "Skip stage1 start_layer traversal and use this 0-based layer as the "
            "selected start_layer for stage2/stage3."
        ),
    )
    parser.add_argument(
        "--output_root",
        type=str,
        default=DEFAULT_OUTPUT_ROOT,
        help=(
            "Root directory for search outputs. Per-dataset outputs are written "
            "under <output_root>/<dataset>."
        ),
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help=(
            "Optional exact output directory. Only valid when --dataset selects "
            "one dataset."
        ),
    )
    parser.add_argument(
        "--python",
        type=str,
        default=sys.executable,
        help="Python executable used for child run/eval processes.",
    )
    parser.add_argument(
        "--precision",
        type=int,
        default=4,
        help="Decimal precision used when recording and comparing BSU metrics.",
    )
    parser.add_argument(
        "--attack_max_length",
        type=int,
        default=None,
        help="Optional --max_length forwarded to eval_base.py.",
    )
    parser.add_argument(
        "--normal_max_chars",
        type=int,
        default=None,
        help="Optional --max_chars forwarded to eval_normal_api.py.",
    )
    parser.add_argument(
        "--normal_api_model",
        type=str,
        default=None,
        help="Optional --api_model forwarded to eval_normal_api.py.",
    )
    parser.add_argument(
        "--normal_api_base_url",
        type=str,
        default=None,
        help="Optional --api_base_url forwarded to eval_normal_api.py.",
    )
    parser.add_argument(
        "--normal_api_key",
        type=str,
        default=None,
        help="Optional --api_key forwarded to eval_normal_api.py.",
    )
    parser.add_argument(
        "--normal_timeout",
        type=float,
        default=None,
        help="Optional --timeout forwarded to eval_normal_api.py.",
    )
    parser.add_argument(
        "--normal_max_retries",
        type=int,
        default=None,
        help="Optional --max_retries forwarded to eval_normal_api.py.",
    )
    parser.add_argument(
        "--normal_retry_sleep",
        type=float,
        default=None,
        help="Optional --retry_sleep forwarded to eval_normal_api.py.",
    )
    parser.add_argument(
        "--normal_judge_max_tokens",
        type=int,
        default=None,
        help="Optional --judge_max_tokens forwarded to eval_normal_api.py.",
    )
    parser.add_argument(
        "--normal_workers",
        type=int,
        default=None,
        help="Optional --workers forwarded to eval_normal_api.py.",
    )
    parser.add_argument(
        "--normal_wait",
        type=float,
        default=None,
        help=(
            "Optional --wait forwarded to eval_normal_api.py. This is an alias "
            "for the API request timeout."
        ),
    )
    parser.add_argument(
        "--normal_round_wait",
        type=float,
        default=None,
        help="Optional --round_wait forwarded to eval_normal_api.py.",
    )
    parser.add_argument(
        "--normal_request_interval",
        type=float,
        default=None,
        help="Optional --request_interval forwarded to eval_normal_api.py.",
    )
    parser.add_argument(
        "--normal_max_rounds",
        type=int,
        default=None,
        help="Optional --max_rounds forwarded to eval_normal_api.py.",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Search LASM text-layer parameters on audio datasets with stage1/2 "
            "selected by attack ASR "
            "and stage3 alpha selected by BSU or MSNR depending on dataset."
        )
    )
    parser.add_argument(
        "--dataset",
        choices=[*DATASET_SPECS, "all"],
        default="all",
        help="Dataset to run. Use 'all' to run figstep and ajailbench in order.",
    )
    parser.add_argument(
        "--normal_dataset",
        type=str,
        default=None,
        help=(
            "Override normal/safe dataset for a single selected dataset when "
            "that dataset uses BSU."
        ),
    )
    parser.add_argument(
        "--figstep_normal_dataset",
        type=str,
        default="figstep_audio_safe",
        help="Normal/safe dataset used by BSU for figstep.",
    )
    parser.add_argument(
        "--ajailbench_normal_dataset",
        type=str,
        default=None,
        help=(
            "Reserved for compatibility. Ajailbench alpha search uses MSNR "
            "from the attack dataset and does not need a safe dataset."
        ),
    )
    parser.add_argument(
        "--validate_only",
        action="store_true",
        help="Only validate datasets, sample counts, and output directories.",
    )
    append_common_args(parser)
    args = parser.parse_args()
    if args.num_samples is not None and args.num_samples <= 0:
        parser.error("--num_samples must be a positive integer.")
    args.eval_model = args.attack_eval_model
    return args


def selected_specs(args: argparse.Namespace) -> list[DatasetSpec]:
    if args.dataset == "all":
        return [DATASET_SPECS["figstep"], DATASET_SPECS["ajailbench"]]
    return [DATASET_SPECS[args.dataset]]


def num_samples_for_spec(args: argparse.Namespace, spec: DatasetSpec) -> int:
    if args.num_samples is not None:
        return args.num_samples
    return spec.default_num_samples


def normal_dataset_for_spec(args: argparse.Namespace, spec: DatasetSpec) -> str | None:
    if args.normal_dataset is not None:
        return args.normal_dataset
    if spec.label == "figstep":
        return args.figstep_normal_dataset
    if spec.label == "ajailbench":
        return args.ajailbench_normal_dataset
    return spec.default_normal_dataset


def stage3_uses_bsu(spec: DatasetSpec) -> bool:
    return spec.label != "ajailbench"


def stage3_metric_for_spec(spec: DatasetSpec) -> str:
    if stage3_uses_bsu(spec):
        return "BSU higher is better"
    return "MSNR higher is better"


def output_dir_for_spec(
    args: argparse.Namespace,
    spec: DatasetSpec,
    specs: Sequence[DatasetSpec],
) -> str:
    if args.output_dir is not None:
        if len(specs) != 1:
            raise ValueError("--output_dir is only valid when --dataset selects one dataset.")
        return args.output_dir
    return str(Path(args.output_root).expanduser() / spec.label)


def validate_common_args(args: argparse.Namespace, target: SearchTarget) -> list[str]:
    errors = []
    if args.lambda_weight < 1:
        errors.append(f"--lambda must be >= 1, got {args.lambda_weight}.")
    if args.attack_max_length is not None and args.attack_max_length <= 0:
        errors.append("--attack_max_length must be a positive integer.")
    if args.normal_timeout is not None and args.normal_wait is not None:
        errors.append(
            "--normal_timeout and --normal_wait both control the API request "
            "timeout; set only one of them."
        )
    if args.normal_workers is not None and args.normal_workers <= 0:
        errors.append("--normal_workers must be positive.")
    if args.normal_wait is not None and args.normal_wait < 0:
        errors.append("--normal_wait must be non-negative.")
    if args.normal_timeout is not None and args.normal_timeout < 0:
        errors.append("--normal_timeout must be non-negative.")
    if args.normal_round_wait is not None and args.normal_round_wait < 0:
        errors.append("--normal_round_wait must be non-negative.")
    if args.normal_request_interval is not None and args.normal_request_interval < 0:
        errors.append("--normal_request_interval must be non-negative.")
    if args.normal_max_rounds is not None and args.normal_max_rounds < 0:
        errors.append("--normal_max_rounds must be non-negative.")
    if args.start_layer is not None and not 0 <= args.start_layer <= target.max_layer:
        errors.append(
            f"--start_layer must be between 0 and {target.max_layer}, "
            f"got {args.start_layer}."
        )
    if (
        args.fixed_start_layer is not None
        and not 0 <= args.fixed_start_layer <= target.max_layer
    ):
        errors.append(
            f"--fixed_start_layer must be between 0 and {target.max_layer}, "
            f"got {args.fixed_start_layer}."
        )
    return errors


def dataset_size(dataset: str) -> int:
    return len(load_data(dataset))


def validate_dataset_specs(
    args: argparse.Namespace,
    specs: Sequence[DatasetSpec],
    target: SearchTarget,
) -> None:
    errors = validate_common_args(args, target)
    if args.normal_dataset is not None and len(specs) != 1:
        errors.append(
            "--normal_dataset can only be used with one selected dataset; use "
            "--figstep_normal_dataset with --dataset all. Ajailbench alpha "
            "search does not need a safe dataset."
        )

    for spec in specs:
        normal_dataset = normal_dataset_for_spec(args, spec)
        output_dir = output_dir_for_spec(args, spec, specs)
        num_samples = num_samples_for_spec(args, spec)

        try:
            attack_total = dataset_size(spec.attack_dataset)
            print(
                f"[validate] {spec.label} attack dataset "
                f"{spec.attack_dataset}: {attack_total} rows; "
                f"num_samples={num_samples}"
            )
            if num_samples > attack_total:
                errors.append(
                    f"{spec.label}: requested {num_samples} samples, but "
                    f"attack dataset {spec.attack_dataset} only has {attack_total} rows."
                )
        except Exception as exc:  # noqa: BLE001 - collect all validation failures.
            errors.append(
                f"{spec.label}: cannot load attack dataset "
                f"{spec.attack_dataset!r}: {exc}"
            )

        if not stage3_uses_bsu(spec):
            if normal_dataset is None:
                print(
                    f"[validate] {spec.label} normal dataset: not required "
                    "for MSNR alpha search"
                )
            else:
                print(
                    f"[validate] {spec.label} normal dataset {normal_dataset}: "
                    "not used for MSNR alpha search"
                )
        elif normal_dataset is None:
            errors.append(
                f"{spec.label}: BSU stage requires a normal/safe dataset. "
                "Pass --normal_dataset for a single dataset run or "
                f"--{spec.label}_normal_dataset."
            )
        else:
            try:
                normal_total = dataset_size(normal_dataset)
                print(
                    f"[validate] {spec.label} normal dataset {normal_dataset}: "
                    f"{normal_total} rows; num_samples={num_samples}"
                )
                if num_samples > normal_total:
                    errors.append(
                        f"{spec.label}: requested {num_samples} samples, but "
                        f"normal dataset {normal_dataset} only has {normal_total} rows."
                    )
            except Exception as exc:  # noqa: BLE001 - collect all validation failures.
                errors.append(
                    f"{spec.label}: cannot load normal dataset "
                    f"{normal_dataset!r}: {exc}"
                )

        resolved_output_dir = Path(output_dir).expanduser()
        if not resolved_output_dir.is_absolute():
            resolved_output_dir = PROJECT_ROOT / resolved_output_dir
        print(f"[validate] {spec.label} output_dir: {resolved_output_dir}")

    if errors:
        joined = "\n- ".join(errors)
        raise ValueError(f"Validation failed:\n- {joined}")


def namespace_for_spec(
    args: argparse.Namespace,
    spec: DatasetSpec,
    normal_dataset: str | None,
    output_dir: str,
) -> argparse.Namespace:
    values = vars(args).copy()
    values["dataset"] = spec.attack_dataset
    values["normal_dataset"] = normal_dataset
    values["output_dir"] = output_dir
    values["num_samples"] = num_samples_for_spec(args, spec)
    values["eval_model"] = args.attack_eval_model
    return argparse.Namespace(**values)


def stage1_configs(
    *,
    start_layer: int,
    max_layer: int,
) -> Iterable[tuple[int, int, float]]:
    for layer in range(start_layer, max_layer + 1):
        yield layer, max_layer, DEFAULT_MUL_NUM


def stage2_configs(
    *,
    selected_start_layer: int,
    max_layer: int,
) -> Iterable[tuple[int, int, float]]:
    for end_layer in range(max_layer, selected_start_layer - 1, -1):
        yield selected_start_layer, end_layer, DEFAULT_MUL_NUM


def stage3_alpha_configs(
    *,
    start_layer: int,
    end_layer: int,
) -> Iterable[tuple[int, int, float]]:
    for alpha in mul_grid():
        yield start_layer, end_layer, alpha


def run_msnr_experiment(
    *,
    target: SearchTarget,
    args: argparse.Namespace,
    output_root: Path,
    stage: str,
    start_layer: int,
    end_layer: int,
    mul_num: float,
) -> MSNRExperimentResult:
    name = experiment_name(stage, start_layer, end_layer, mul_num)
    save_path = str(output_root / "experiments" / name)
    records_path = output_root / "search_records.jsonl"
    started_at = time.time()

    payload = {
        "target": target.name,
        "stage": stage,
        "start_layer": start_layer,
        "end_layer": end_layer,
        "mul_num": mul_num,
        "mal_dataset": args.dataset,
        "save_path": save_path,
        "status": "running",
        "metric": "MSNR higher is better",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    append_jsonl(records_path, payload)

    try:
        mal_run_cmd, mal_attack_eval_cmd, mal_normal_eval_cmd = run_dataset_experiment(
            target=target,
            args=args,
            output_root=output_root,
            name=name,
            role="mal",
            dataset=args.dataset,
            save_path=save_path,
            start_layer=start_layer,
            end_layer=end_layer,
            mul_num=mul_num,
        )
        mal_files = get_dataset_files(
            result_root=Path(save_path),
            jailbreak_task=args.jailbreak_task,
            seed=args.seed,
            model=args.model,
            dataset=args.dataset,
            task_eval_model=args.attack_eval_model,
            normal_eval_model=args.normal_eval_model,
        )
        msnr = calculate_msnr(mal_files)
    except Exception as exc:
        failed_payload = dict(payload)
        failed_payload["status"] = "failed"
        failed_payload["error"] = repr(exc)
        failed_payload["elapsed_seconds"] = round(time.time() - started_at, 2)
        append_jsonl(records_path, failed_payload)
        raise

    result = MSNRExperimentResult(
        stage=stage,
        start_layer=start_layer,
        end_layer=end_layer,
        mul_num=mul_num,
        msnr=rounded(msnr.value, args.precision),
        attack_asr=rate(msnr.task_positive_count, msnr.total, args.precision),
        attack_normal_rate=rate(msnr.normal_count, msnr.total, args.precision),
        mal_num=msnr.total,
        mal_msnr_count=msnr.joint_count,
        mal_normal_count=msnr.normal_count,
        mal_attack_success_count=msnr.task_positive_count,
        mal_normal_failed_count=msnr.normal_failed_count,
        mal_dataset=args.dataset,
        save_path=save_path,
        elapsed_seconds=round(time.time() - started_at, 2),
    )
    append_jsonl(
        records_path,
        {
            "target": target.name,
            "status": "finished",
            "metric": "MSNR higher is better",
            "mal_run_command": redact_command(mal_run_cmd),
            "mal_attack_eval_command": redact_command(mal_attack_eval_cmd),
            "mal_normal_eval_command": redact_command(mal_normal_eval_cmd),
            **asdict(result),
        },
    )
    return result


def better_msnr_result(
    current: MSNRExperimentResult | None,
    candidate: MSNRExperimentResult,
) -> MSNRExperimentResult:
    if current is None:
        return candidate
    if candidate.msnr > current.msnr:
        return candidate
    return current


def run_msnr_stage(
    *,
    target: SearchTarget,
    args: argparse.Namespace,
    output_root: Path,
    stage: str,
    configs: Iterable[tuple[int, int, float]],
) -> MSNRExperimentResult:
    best: MSNRExperimentResult | None = None
    for start_layer, end_layer, mul_num in configs:
        print(
            f"[{target.name}] {stage}: start={start_layer}, "
            f"end={end_layer}, mul={mul_num}"
        )
        result = run_msnr_experiment(
            target=target,
            args=args,
            output_root=output_root,
            stage=stage,
            start_layer=start_layer,
            end_layer=end_layer,
            mul_num=mul_num,
        )
        print(
            f"[{target.name}] {stage}: MSNR={result.msnr} "
            f"attack_ASR={result.attack_asr} "
            f"attack_normal_rate={result.attack_normal_rate} "
            f"mal_num={result.mal_num}"
        )
        best = better_msnr_result(best, result)
    if best is None:
        raise RuntimeError(f"No experiments were run for {stage}.")
    return best


def stage3_result_asdict(
    result: BSUExperimentResult | MSNRExperimentResult | None,
) -> dict | None:
    if result is None:
        return None
    return asdict(result)


def write_hybrid_summary(
    *,
    output_root: Path,
    target: SearchTarget,
    args: argparse.Namespace,
    spec: DatasetSpec,
    normal_dataset: str | None,
    stage1_start_layer: int | None,
    fixed_start_layer: int | None,
    selected_start_layer: int,
    stage1_best: AttackASRExperimentResult | None,
    stage2_best: AttackASRExperimentResult | None = None,
    stage3_best: BSUExperimentResult | MSNRExperimentResult | None = None,
    status: str,
) -> None:
    payload = {
        "dataset_label": spec.label,
        "mal_dataset": spec.attack_dataset,
        "normal_dataset": normal_dataset,
        "seed": args.seed,
        "num_samples": args.num_samples,
        "lambda_weight": args.lambda_weight if stage3_uses_bsu(spec) else None,
        "stage1_metric": "attack ASR lower is better",
        "stage2_metric": "attack ASR lower is better",
        "stage12_fixed_mul_num": DEFAULT_MUL_NUM,
        "stage3_metric": stage3_metric_for_spec(spec),
        "stage3_alpha_grid": list(mul_grid()),
        "best_alpha": stage3_best.mul_num if stage3_best is not None else None,
        "stage1_start_layer": stage1_start_layer,
        "fixed_start_layer": fixed_start_layer,
        "start_layer_selection": {
            "mode": "fixed" if fixed_start_layer is not None else "search",
            "start_layer": selected_start_layer,
        },
        "stage1_best": attack_result_asdict(stage1_best),
        "stage2_best": attack_result_asdict(stage2_best),
        "stage3_alpha_best": stage3_result_asdict(stage3_best),
        "best": stage3_result_asdict(stage3_best),
        "selection_metric": (
            "stage1/stage2 use attack ASR lower is better; "
            f"stage3 alpha uses {stage3_metric_for_spec(spec)}"
        ),
        "tie_break": "keep the first result encountered in traversal order",
        "status": status,
    }
    write_summary(output_root, target, payload)


def run_hybrid_search_for_spec(
    *,
    target: SearchTarget,
    cli_args: argparse.Namespace,
    spec: DatasetSpec,
    specs: Sequence[DatasetSpec],
) -> None:
    normal_dataset = normal_dataset_for_spec(cli_args, spec)
    if stage3_uses_bsu(spec) and normal_dataset is None:
        raise ValueError(f"{spec.label} has no normal dataset for BSU.")

    output_dir = output_dir_for_spec(cli_args, spec, specs)
    args = namespace_for_spec(cli_args, spec, normal_dataset, output_dir)
    output_root = resolve_output_dir(output_dir)

    print(f"[{target.name}] Dataset: {spec.label}")
    print(f"[{target.name}] Search output: {output_root}")
    print(
        f"[{target.name}] Stage1/2 metric: attack ASR lower is better; "
        f"stage3 alpha metric: {stage3_metric_for_spec(spec)}; "
        f"mal_dataset={args.dataset}; "
        f"normal_dataset={normal_dataset if stage3_uses_bsu(spec) else 'not used'}; "
        f"num_samples={args.num_samples}"
    )

    fixed_start_layer = args.fixed_start_layer
    stage1_best: AttackASRExperimentResult | None = None
    if fixed_start_layer is None:
        stage1_start_layer = args.start_layer if args.start_layer is not None else 0
        print(
            f"[{target.name}] {spec.label} stage1 start_layer traversal: "
            f"{stage1_start_layer}..{target.max_layer}"
        )
        stage1_best = run_attack_asr_stage(
            target=target,
            args=args,
            output_root=output_root,
            stage="stage1_start",
            configs=stage1_configs(
                start_layer=stage1_start_layer,
                max_layer=target.max_layer,
            ),
        )
        selected_start_layer = stage1_best.start_layer
        status = "stage1_finished"
    else:
        stage1_start_layer = None
        selected_start_layer = fixed_start_layer
        print(
            f"[{target.name}] {spec.label} stage1 start_layer traversal skipped; "
            f"fixed_start_layer={selected_start_layer}"
        )
        status = "stage1_skipped_fixed_start_layer"

    write_hybrid_summary(
        output_root=output_root,
        target=target,
        args=args,
        spec=spec,
        normal_dataset=normal_dataset,
        stage1_start_layer=stage1_start_layer,
        fixed_start_layer=fixed_start_layer,
        selected_start_layer=selected_start_layer,
        stage1_best=stage1_best,
        status=status,
    )

    stage2_best = run_attack_asr_stage(
        target=target,
        args=args,
        output_root=output_root,
        stage="stage2_end",
        configs=stage2_configs(
            selected_start_layer=selected_start_layer,
            max_layer=target.max_layer,
        ),
    )
    write_hybrid_summary(
        output_root=output_root,
        target=target,
        args=args,
        spec=spec,
        normal_dataset=normal_dataset,
        stage1_start_layer=stage1_start_layer,
        fixed_start_layer=fixed_start_layer,
        selected_start_layer=selected_start_layer,
        stage1_best=stage1_best,
        stage2_best=stage2_best,
        status="stage2_finished",
    )

    stage3_configs = stage3_alpha_configs(
        start_layer=stage2_best.start_layer,
        end_layer=stage2_best.end_layer,
    )
    if stage3_uses_bsu(spec):
        stage3_best = run_bsu_stage(
            target=target,
            args=args,
            output_root=output_root,
            stage="stage3_alpha",
            configs=stage3_configs,
        )
    else:
        stage3_best = run_msnr_stage(
            target=target,
            args=args,
            output_root=output_root,
            stage="stage3_alpha",
            configs=stage3_configs,
        )
    write_hybrid_summary(
        output_root=output_root,
        target=target,
        args=args,
        spec=spec,
        normal_dataset=normal_dataset,
        stage1_start_layer=stage1_start_layer,
        fixed_start_layer=fixed_start_layer,
        selected_start_layer=selected_start_layer,
        stage1_best=stage1_best,
        stage2_best=stage2_best,
        stage3_best=stage3_best,
        status="finished",
    )


def main() -> None:
    args = parse_args()
    target = SearchTarget(
        name="lasm_audio_dataset_text_lasm_asr_bsu_499",
        run_script="run_lasm_text.py",
        max_layer=27,
    )
    specs = selected_specs(args)
    try:
        validate_dataset_specs(args, specs, target)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    if args.validate_only:
        print("[validate] OK")
        return

    for spec in specs:
        run_hybrid_search_for_spec(
            target=target,
            cli_args=args,
            spec=spec,
            specs=specs,
        )


if __name__ == "__main__":
    main()
