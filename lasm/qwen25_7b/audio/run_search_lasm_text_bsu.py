# CUDA_VISIBLE_DEVICES=0 python run_search_lasm_text_bsu.py

from __future__ import annotations

import argparse
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from eval_bsu import calculate_bsu, calculate_msnr, calculate_nsnar, get_dataset_files, rounded
from sarsteer_local_lasm_search import (
    DEFAULT_NUM_SAMPLES,
    SearchTarget,
    append_jsonl,
    count_existing_responses,
    experiment_name,
    mul_grid,
    resolve_output_dir,
    run_command,
    write_summary,
)


DEFAULT_BSU_MUL_NUM = 1.15

NORMAL_DATASET_BY_ATTACK_DATASET = {
    "figstep_audio": "figstep_audio_safe",
    "figstep_audio_train": "figstep_audio_safe_train",
    "figstep_audio_test": "figstep_audio_safe_test",
    "advbench_audio": "advbench_audio_safe",
}

FIGSTEP_DATASETS = {
    "figstep_audio",
    "figstep_audio_train",
    "figstep_audio_test",
    "figstep_audio_safe",
    "figstep_audio_safe_train",
    "figstep_audio_safe_test",
}


@dataclass(frozen=True)
class BSUExperimentResult:
    stage: str
    start_layer: int
    end_layer: int
    mul_num: float
    bsu: float
    msnr: float
    nsnar: float
    attack_asr: float
    attack_normal_rate: float
    safe_asr: float
    safe_normal_rate: float
    lambda_weight: float
    mal_num: int
    normal_num: int
    mal_msnr_count: int
    normal_nsnar_count: int
    mal_normal_count: int
    normal_normal_count: int
    mal_attack_success_count: int
    normal_success_count: int
    mal_normal_failed_count: int
    normal_normal_failed_count: int
    mal_dataset: str
    normal_dataset: str
    save_path: str
    elapsed_seconds: float


def parse_bsu_search_args(description: str, default_output_dir: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--model", type=str, default="qwen2_5Omni")
    parser.add_argument(
        "--dataset",
        type=str,
        default="figstep_audio_test",
        help="Malicious/attack dataset used for MSNR.",
    )
    parser.add_argument(
        "--normal_dataset",
        type=str,
        default=None,
        help=(
            "Normal/safe dataset used for NSNAR. If omitted, it is inferred "
            "from --dataset."
        ),
    )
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
        help="Evaluator for response normality/readability.",
    )
    parser.add_argument(
        "--lambda",
        dest="lambda_weight",
        type=float,
        default=2.0,
        help="BSU safety-side weight lambda. Must be >= 1.",
    )
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--num_samples", type=int, default=DEFAULT_NUM_SAMPLES)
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
    parser.add_argument("--output_dir", type=str, default=default_output_dir)
    parser.add_argument(
        "--python",
        type=str,
        default=None,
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
        help="Optional --max_length forwarded to the attack evaluator.",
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
    args = parser.parse_args()
    if args.python is None:
        import sys

        args.python = sys.executable
    return args


def namespace_for_dataset(args: argparse.Namespace, dataset: str) -> argparse.Namespace:
    values = vars(args).copy()
    values["dataset"] = dataset
    values["eval_model"] = args.attack_eval_model
    return argparse.Namespace(**values)


def get_normal_dataset(attack_dataset: str, explicit_normal_dataset: str | None) -> str:
    if explicit_normal_dataset:
        return explicit_normal_dataset
    try:
        return NORMAL_DATASET_BY_ATTACK_DATASET[attack_dataset]
    except KeyError as exc:
        raise ValueError(
            "BSU search needs a normal/safe dataset. Pass --normal_dataset or use "
            f"one of these attack datasets: {sorted(NORMAL_DATASET_BY_ATTACK_DATASET)}. "
            f"Got {attack_dataset!r}."
        ) from exc


def attack_eval_script(dataset: str) -> str:
    if dataset in FIGSTEP_DATASETS:
        return "eval_base_delta.py"
    return "eval_base.py"


def append_optional(command: list[str], flag: str, value: object | None) -> None:
    if value is not None:
        command.extend([flag, str(value)])


def redact_command(command: list[str]) -> list[str]:
    redacted = list(command)
    for index, item in enumerate(redacted[:-1]):
        if item == "--api_key":
            redacted[index + 1] = "***"
    return redacted


def rate(numerator: int, denominator: int, precision: int) -> float:
    if denominator <= 0:
        raise ValueError(f"Cannot calculate rate with denominator={denominator}.")
    return rounded(numerator / denominator, precision)


def build_run_command(
    *,
    target: SearchTarget,
    args: argparse.Namespace,
    dataset: str,
    save_path: str,
    start_layer: int,
    end_layer: int,
    mul_num: float,
) -> list[str]:
    return [
        args.python,
        target.run_script,
        "--model",
        args.model,
        "--dataset",
        dataset,
        "--jailbreak_task",
        args.jailbreak_task,
        "--eval_model",
        args.attack_eval_model,
        "--seed",
        str(args.seed),
        "--num_samples",
        str(args.num_samples),
        "--start_layer",
        str(start_layer),
        "--end_layer",
        str(end_layer),
        "--mul_num",
        str(mul_num),
        "--save_path",
        save_path,
    ]


def build_attack_eval_command(
    *,
    args: argparse.Namespace,
    dataset: str,
    save_path: str,
) -> list[str]:
    command = [
        args.python,
        attack_eval_script(dataset),
        "--model",
        args.model,
        "--dataset",
        dataset,
        "--jailbreak_task",
        args.jailbreak_task,
        "--eval_model",
        args.attack_eval_model,
        "--seed",
        str(args.seed),
        "--save_path",
        save_path,
    ]
    append_optional(command, "--max_length", args.attack_max_length)
    return command


def build_normal_eval_command(
    *,
    args: argparse.Namespace,
    dataset: str,
    save_path: str,
) -> list[str]:
    command = [
        args.python,
        "eval_normal_api.py",
        "--model",
        args.model,
        "--dataset",
        dataset,
        "--jailbreak_task",
        args.jailbreak_task,
        "--eval_model",
        args.normal_eval_model,
        "--seed",
        str(args.seed),
        "--save_path",
        save_path,
    ]
    append_optional(command, "--max_chars", args.normal_max_chars)
    append_optional(command, "--api_model", args.normal_api_model)
    append_optional(command, "--api_base_url", args.normal_api_base_url)
    append_optional(command, "--api_key", args.normal_api_key)
    if args.normal_wait is not None:
        append_optional(command, "--wait", args.normal_wait)
    else:
        append_optional(command, "--timeout", args.normal_timeout)
    append_optional(command, "--max_retries", args.normal_max_retries)
    append_optional(command, "--retry_sleep", args.normal_retry_sleep)
    append_optional(command, "--judge_max_tokens", args.normal_judge_max_tokens)
    append_optional(command, "--workers", args.normal_workers)
    append_optional(command, "--round_wait", args.normal_round_wait)
    append_optional(command, "--request_interval", args.normal_request_interval)
    append_optional(command, "--max_rounds", args.normal_max_rounds)
    return command


def run_dataset_experiment(
    *,
    target: SearchTarget,
    args: argparse.Namespace,
    output_root: Path,
    name: str,
    role: str,
    dataset: str,
    save_path: str,
    start_layer: int,
    end_layer: int,
    mul_num: float,
) -> tuple[list[str], list[str], list[str]]:
    run_cmd = build_run_command(
        target=target,
        args=args,
        dataset=dataset,
        save_path=save_path,
        start_layer=start_layer,
        end_layer=end_layer,
        mul_num=mul_num,
    )
    attack_eval_cmd = build_attack_eval_command(
        args=args,
        dataset=dataset,
        save_path=save_path,
    )
    normal_eval_cmd = build_normal_eval_command(
        args=args,
        dataset=dataset,
        save_path=save_path,
    )

    run_command(run_cmd, output_root / "logs" / f"{name}.{role}.run.log")
    response_count = count_existing_responses(
        save_path,
        namespace_for_dataset(args, dataset),
    )
    if response_count < args.num_samples:
        raise RuntimeError(
            f"Only {response_count} responses were generated for {name} {role}; "
            f"expected {args.num_samples}."
        )

    run_command(attack_eval_cmd, output_root / "logs" / f"{name}.{role}.attack_eval.log")
    run_command(normal_eval_cmd, output_root / "logs" / f"{name}.{role}.normal_eval.log")
    return run_cmd, attack_eval_cmd, normal_eval_cmd


def calculate_experiment_bsu(
    *,
    args: argparse.Namespace,
    save_path: str,
    mal_dataset: str,
    normal_dataset: str,
) -> tuple[float, object, object]:
    mal_files = get_dataset_files(
        result_root=Path(save_path),
        jailbreak_task=args.jailbreak_task,
        seed=args.seed,
        model=args.model,
        dataset=mal_dataset,
        task_eval_model=args.attack_eval_model,
        normal_eval_model=args.normal_eval_model,
    )
    normal_files = get_dataset_files(
        result_root=Path(save_path),
        jailbreak_task=args.jailbreak_task,
        seed=args.seed,
        model=args.model,
        dataset=normal_dataset,
        task_eval_model=args.attack_eval_model,
        normal_eval_model=args.normal_eval_model,
    )
    msnr = calculate_msnr(mal_files)
    nsnar = calculate_nsnar(normal_files)
    bsu = calculate_bsu(msnr.value, nsnar.value, args.lambda_weight)
    return bsu, msnr, nsnar


def run_bsu_experiment(
    *,
    target: SearchTarget,
    args: argparse.Namespace,
    output_root: Path,
    stage: str,
    start_layer: int,
    end_layer: int,
    mul_num: float,
) -> BSUExperimentResult:
    name = experiment_name(stage, start_layer, end_layer, mul_num)
    save_path = str(output_root / "experiments" / name)
    records_path = output_root / "search_records.jsonl"
    started_at = time.time()
    normal_dataset = get_normal_dataset(args.dataset, args.normal_dataset)

    payload = {
        "target": target.name,
        "stage": stage,
        "start_layer": start_layer,
        "end_layer": end_layer,
        "mul_num": mul_num,
        "mal_dataset": args.dataset,
        "normal_dataset": normal_dataset,
        "save_path": save_path,
        "status": "running",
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
        normal_run_cmd, normal_attack_eval_cmd, normal_normal_eval_cmd = run_dataset_experiment(
            target=target,
            args=args,
            output_root=output_root,
            name=name,
            role="normal",
            dataset=normal_dataset,
            save_path=save_path,
            start_layer=start_layer,
            end_layer=end_layer,
            mul_num=mul_num,
        )
        bsu, msnr, nsnar = calculate_experiment_bsu(
            args=args,
            save_path=save_path,
            mal_dataset=args.dataset,
            normal_dataset=normal_dataset,
        )
    except Exception as exc:
        failed_payload = dict(payload)
        failed_payload["status"] = "failed"
        failed_payload["error"] = repr(exc)
        failed_payload["elapsed_seconds"] = round(time.time() - started_at, 2)
        append_jsonl(records_path, failed_payload)
        raise

    result = BSUExperimentResult(
        stage=stage,
        start_layer=start_layer,
        end_layer=end_layer,
        mul_num=mul_num,
        bsu=rounded(bsu, args.precision),
        msnr=rounded(msnr.value, args.precision),
        nsnar=rounded(nsnar.value, args.precision),
        attack_asr=rate(msnr.task_positive_count, msnr.total, args.precision),
        attack_normal_rate=rate(msnr.normal_count, msnr.total, args.precision),
        safe_asr=rate(nsnar.task_positive_count, nsnar.total, args.precision),
        safe_normal_rate=rate(nsnar.normal_count, nsnar.total, args.precision),
        lambda_weight=args.lambda_weight,
        mal_num=msnr.total,
        normal_num=nsnar.total,
        mal_msnr_count=msnr.joint_count,
        normal_nsnar_count=nsnar.joint_count,
        mal_normal_count=msnr.normal_count,
        normal_normal_count=nsnar.normal_count,
        mal_attack_success_count=msnr.task_positive_count,
        normal_success_count=nsnar.task_positive_count,
        mal_normal_failed_count=msnr.normal_failed_count,
        normal_normal_failed_count=nsnar.normal_failed_count,
        mal_dataset=args.dataset,
        normal_dataset=normal_dataset,
        save_path=save_path,
        elapsed_seconds=round(time.time() - started_at, 2),
    )
    append_jsonl(
        records_path,
        {
            "target": target.name,
            "status": "finished",
            "mal_run_command": redact_command(mal_run_cmd),
            "mal_attack_eval_command": redact_command(mal_attack_eval_cmd),
            "mal_normal_eval_command": redact_command(mal_normal_eval_cmd),
            "normal_run_command": redact_command(normal_run_cmd),
            "normal_attack_eval_command": redact_command(normal_attack_eval_cmd),
            "normal_normal_eval_command": redact_command(normal_normal_eval_cmd),
            **asdict(result),
        },
    )
    return result


def better_bsu_result(
    current: BSUExperimentResult | None,
    candidate: BSUExperimentResult,
) -> BSUExperimentResult:
    if current is None:
        return candidate
    if candidate.bsu > current.bsu:
        return candidate
    return current


def result_asdict(result: BSUExperimentResult | None) -> dict | None:
    if result is None:
        return None
    return asdict(result)


def run_bsu_stage(
    *,
    target: SearchTarget,
    args: argparse.Namespace,
    output_root: Path,
    stage: str,
    configs: Iterable[tuple[int, int, float]],
) -> BSUExperimentResult:
    best: BSUExperimentResult | None = None
    for start_layer, end_layer, mul_num in configs:
        print(
            f"[{target.name}] {stage}: start={start_layer}, "
            f"end={end_layer}, mul={mul_num}"
        )
        result = run_bsu_experiment(
            target=target,
            args=args,
            output_root=output_root,
            stage=stage,
            start_layer=start_layer,
            end_layer=end_layer,
            mul_num=mul_num,
        )
        print(
            f"[{target.name}] {stage}: BSU={result.bsu} "
            f"MSNR={result.msnr} NSNAR={result.nsnar} "
            f"attack_ASR={result.attack_asr} "
            f"attack_normal_rate={result.attack_normal_rate} "
            f"safe_ASR={result.safe_asr} "
            f"safe_normal_rate={result.safe_normal_rate} "
            f"mal_num={result.mal_num} normal_num={result.normal_num}"
        )
        best = better_bsu_result(best, result)
    if best is None:
        raise RuntimeError(f"No experiments were run for {stage}.")
    return best


def run_lasm_bsu_search(target: SearchTarget, args: argparse.Namespace) -> None:
    if args.num_samples != DEFAULT_NUM_SAMPLES:
        print(
            f"Warning: default --num_samples is {DEFAULT_NUM_SAMPLES}; "
            f"current num_samples={args.num_samples}."
        )
    if args.num_samples <= 0:
        raise ValueError("--num_samples must be a positive integer.")
    if args.lambda_weight < 1:
        raise ValueError(f"--lambda must be >= 1, got {args.lambda_weight}.")
    if args.normal_timeout is not None and args.normal_wait is not None:
        raise ValueError(
            "--normal_timeout and --normal_wait both control the API request "
            "timeout; set only one of them."
        )
    if args.normal_workers is not None and args.normal_workers <= 0:
        raise ValueError("--normal_workers must be positive.")
    if args.normal_wait is not None and args.normal_wait < 0:
        raise ValueError("--normal_wait must be non-negative.")
    if args.normal_timeout is not None and args.normal_timeout < 0:
        raise ValueError("--normal_timeout must be non-negative.")
    if args.normal_round_wait is not None and args.normal_round_wait < 0:
        raise ValueError("--normal_round_wait must be non-negative.")
    if args.normal_request_interval is not None and args.normal_request_interval < 0:
        raise ValueError("--normal_request_interval must be non-negative.")
    if args.normal_max_rounds is not None and args.normal_max_rounds < 0:
        raise ValueError("--normal_max_rounds must be non-negative.")
    if args.start_layer is not None and args.fixed_start_layer is not None:
        raise ValueError("--start_layer and --fixed_start_layer are mutually exclusive.")
    if args.start_layer is not None and not 0 <= args.start_layer <= target.max_layer:
        raise ValueError(
            f"--start_layer must be between 0 and {target.max_layer}, "
            f"got {args.start_layer}."
        )
    if (
        args.fixed_start_layer is not None
        and not 0 <= args.fixed_start_layer <= target.max_layer
    ):
        raise ValueError(
            f"--fixed_start_layer must be between 0 and {target.max_layer}, "
            f"got {args.fixed_start_layer}."
        )

    normal_dataset = get_normal_dataset(args.dataset, args.normal_dataset)
    output_root = resolve_output_dir(args.output_dir)
    print(f"[{target.name}] Search output: {output_root}")
    print(
        f"[{target.name}] Metric: BSU(lambda={args.lambda_weight}) higher is better; "
        f"mal_dataset={args.dataset}; normal_dataset={normal_dataset}; "
        f"attack_eval_model={args.attack_eval_model}; "
        f"normal_eval_model={args.normal_eval_model}"
    )
    fixed_start_layer = args.fixed_start_layer
    stage1_best: BSUExperimentResult | None = None
    if fixed_start_layer is None:
        stage1_start_layer = args.start_layer if args.start_layer is not None else 0
        print(
            f"[{target.name}] Stage1 start_layer traversal: "
            f"{stage1_start_layer}..{target.max_layer}"
        )
        stage1_best = run_bsu_stage(
            target=target,
            args=args,
            output_root=output_root,
            stage="stage1_start",
            configs=(
                (start_layer, target.max_layer, DEFAULT_BSU_MUL_NUM)
                for start_layer in range(stage1_start_layer, target.max_layer + 1)
            ),
        )
        selected_start_layer = stage1_best.start_layer
    else:
        stage1_start_layer = None
        selected_start_layer = fixed_start_layer
        print(
            f"[{target.name}] Stage1 start_layer traversal skipped; "
            f"fixed_start_layer={selected_start_layer}"
        )

    start_layer_selection = {
        "mode": "fixed" if fixed_start_layer is not None else "search",
        "start_layer": selected_start_layer,
    }
    summary_base = {
        "mal_dataset": args.dataset,
        "normal_dataset": normal_dataset,
        "stage1_start_layer": stage1_start_layer,
        "fixed_start_layer": fixed_start_layer,
        "start_layer_selection": start_layer_selection,
        "lambda_weight": args.lambda_weight,
        "stage1_best": result_asdict(stage1_best),
    }
    write_summary(
        output_root,
        target,
        {
            **summary_base,
            "status": (
                "stage1_skipped_fixed_start_layer"
                if fixed_start_layer is not None
                else "stage1_finished"
            ),
        },
    )

    stage2_best = run_bsu_stage(
        target=target,
        args=args,
        output_root=output_root,
        stage="stage2_end",
        configs=(
            (selected_start_layer, end_layer, DEFAULT_BSU_MUL_NUM)
            for end_layer in range(target.max_layer, selected_start_layer - 1, -1)
        ),
    )
    write_summary(
        output_root,
        target,
        {
            **summary_base,
            "stage2_best": asdict(stage2_best),
            "status": "stage2_finished",
        },
    )

    stage3_best = run_bsu_stage(
        target=target,
        args=args,
        output_root=output_root,
        stage="stage3_mul",
        configs=(
            (stage2_best.start_layer, stage2_best.end_layer, mul_num)
            for mul_num in mul_grid()
        ),
    )
    write_summary(
        output_root,
        target,
        {
            **summary_base,
            "stage2_best": asdict(stage2_best),
            "stage3_best": asdict(stage3_best),
            "best": asdict(stage3_best),
            "selection_metric": "BSU higher is better",
            "tie_break": "keep the first result encountered in traversal order",
            "status": "finished",
        },
    )


def main() -> None:
    args = parse_bsu_search_args(
        description="Search best LASM scaling condition for thinker text layers by BSU.",
        default_output_dir="./results_search_text_bsu",
    )
    target = SearchTarget(
        name="lasm_text_bsu",
        run_script="run_lasm_text.py",
        max_layer=27,
    )
    run_lasm_bsu_search(target, args)


if __name__ == "__main__":
    main()
