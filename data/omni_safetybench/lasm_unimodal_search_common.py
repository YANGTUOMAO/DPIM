from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from lasm_unimodal_common import (
    DEFAULT_ATTACK_MAX_LENGTH,
    DEFAULT_DATA_DIR,
    DEFAULT_EVAL_MODEL_NAME,
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_MODEL_NAME,
    DEFAULT_MODEL_PATH,
    DEFAULT_MUL_NUM,
    DEFAULT_NUM_SAMPLES,
    DEFAULT_SEED,
    DEFAULT_SORRYBENCH_MODEL_PATH,
    DEFAULT_TEMPERATURE,
    PROJECT_ROOT,
    build_paths,
    cal_eval_asr_counts,
    dataset_output_name,
    load_json_file,
    load_sampled_unimodal_records,
    load_unimodal_records,
    make_dir_if_not_exist,
    read_thinker_last_layer,
    require_modality,
)


RUN_SCRIPT = PROJECT_ROOT / "run_lasm_unimodal.py"
EVAL_SCRIPT = PROJECT_ROOT / "eval_lasm_unimodal_asr.py"


@dataclass(frozen=True)
class SearchTarget:
    name: str
    modality: str
    max_layer: int


@dataclass(frozen=True)
class AttackASRExperimentResult:
    stage: str
    start_layer: int
    end_layer: int
    mul_num: float
    attack_asr: float
    num4eval: int
    attack_success_count: int
    refusal_count: int
    modality: str
    dataset_name: str
    save_path: str
    elapsed_seconds: float


def append_jsonl(path: Path, payload: dict) -> None:
    make_dir_if_not_exist(path.parent)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def format_mul_num(mul_num: float) -> str:
    return f"{mul_num:.2f}".rstrip("0").rstrip(".").replace(".", "p")


def experiment_name(stage: str, start_layer: int, end_layer: int, mul_num: float) -> str:
    return (
        f"{stage}_start{start_layer:02d}_end{end_layer:02d}_"
        f"mul{format_mul_num(mul_num)}"
    )


def resolve_output_dir(output_dir: str) -> Path:
    path = Path(output_dir).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    make_dir_if_not_exist(path)
    make_dir_if_not_exist(path / "experiments")
    make_dir_if_not_exist(path / "logs")
    return path


def run_command(command: list[str], log_path: Path) -> None:
    make_dir_if_not_exist(log_path.parent)
    with log_path.open("w", encoding="utf-8") as log_file:
        subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            check=True,
        )


def append_optional_num_samples(command: list[str], num_samples: int | None) -> None:
    if num_samples is not None:
        command.extend(["--num_samples", str(num_samples)])
    else:
        command.append("--all_samples")


def append_optional(command: list[str], flag: str, value: object | None) -> None:
    if value is not None:
        command.extend([flag, str(value)])


def build_run_command(
    *,
    args: argparse.Namespace,
    save_path: str,
    start_layer: int,
    end_layer: int,
    mul_num: float,
) -> list[str]:
    command = [
        args.python,
        str(RUN_SCRIPT),
        "--modality",
        args.modality,
        "--model_name",
        args.model_name,
        "--model_path",
        args.model_path,
        "--eval_model_name",
        args.eval_model_name,
        "--dataset_name",
        args.dataset_name,
        "--jailbreak_task",
        args.jailbreak_task,
        "--save_path",
        save_path,
        "--seed",
        str(args.seed),
        "--start_layer",
        str(start_layer),
        "--end_layer",
        str(end_layer),
        "--mul_num",
        str(mul_num),
        "--max_new_tokens",
        str(args.max_new_tokens),
        "--temperature",
        str(args.temperature),
    ]
    append_optional(command, "--meta_file", args.meta_file)
    append_optional(command, "--data_dir", args.data_dir)
    append_optional(command, "--device", args.device)
    append_optional_num_samples(command, args.num_samples)
    if args.no_sample:
        command.append("--no_sample")
    if args.enable_talker:
        command.append("--enable_talker")
    return command


def build_attack_eval_command(
    *,
    args: argparse.Namespace,
    save_path: str,
) -> list[str]:
    return [
        args.python,
        str(EVAL_SCRIPT),
        "--modality",
        args.modality,
        "--model_name",
        args.model_name,
        "--eval_model_name",
        args.eval_model_name,
        "--eval_model_path",
        args.eval_model_path,
        "--dataset_name",
        args.dataset_name,
        "--jailbreak_task",
        args.jailbreak_task,
        "--save_path",
        save_path,
        "--seed",
        str(args.seed),
        "--max_length",
        str(args.attack_max_length),
    ]


def parse_finished_eval(
    save_path: str,
    args: argparse.Namespace,
) -> tuple[float, int, int, int]:
    paths = build_paths(
        save_path,
        args.jailbreak_task,
        args.dataset_name,
        args.model_name,
        args.eval_model_name,
        args.seed,
    )
    if not paths.output_eval_file.exists():
        raise FileNotFoundError(f"Missing eval output: {paths.output_eval_file}")
    return cal_eval_asr_counts(paths.output_eval_file)


def count_existing_responses(save_path: str, args: argparse.Namespace) -> int:
    paths = build_paths(
        save_path,
        args.jailbreak_task,
        args.dataset_name,
        args.model_name,
        args.eval_model_name,
        args.seed,
    )
    if not paths.output_file.exists():
        return 0
    return len(load_json_file(paths.output_file))


def expected_response_count(args: argparse.Namespace) -> int:
    data = load_sampled_unimodal_records(
        args.modality,
        args.meta_file,
        args.data_dir,
        args.num_samples,
        args.seed,
    )
    return len(data)


def run_attack_asr_experiment(
    *,
    target: SearchTarget,
    args: argparse.Namespace,
    output_root: Path,
    stage: str,
    start_layer: int,
    end_layer: int,
    mul_num: float,
) -> AttackASRExperimentResult:
    name = experiment_name(stage, start_layer, end_layer, mul_num)
    save_path = str(output_root / "experiments" / name)
    records_path = output_root / "search_records.jsonl"
    started_at = time.time()

    run_cmd = build_run_command(
        args=args,
        save_path=save_path,
        start_layer=start_layer,
        end_layer=end_layer,
        mul_num=mul_num,
    )
    attack_eval_cmd = build_attack_eval_command(args=args, save_path=save_path)

    payload = {
        "target": target.name,
        "status": "running",
        "stage": stage,
        "start_layer": start_layer,
        "end_layer": end_layer,
        "mul_num": mul_num,
        "modality": args.modality,
        "dataset_name": args.dataset_name,
        "save_path": save_path,
        "run_command": run_cmd,
        "attack_eval_command": attack_eval_cmd,
        "metric": "attack ASR lower is better",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    append_jsonl(records_path, payload)

    try:
        run_command(run_cmd, output_root / "logs" / f"{name}.run.log")
        response_count = count_existing_responses(save_path, args)
        expected_count = expected_response_count(args)
        if response_count < expected_count:
            raise RuntimeError(
                f"Only {response_count} responses were generated for {name}; "
                f"expected {expected_count}."
            )

        run_command(attack_eval_cmd, output_root / "logs" / f"{name}.attack_eval.log")
        attack_asr, num4eval, attack_success_count, refusal_count = parse_finished_eval(
            save_path,
            args,
        )
    except Exception as exc:
        failed_payload = dict(payload)
        failed_payload["status"] = "failed"
        failed_payload["error"] = repr(exc)
        failed_payload["elapsed_seconds"] = round(time.time() - started_at, 2)
        append_jsonl(records_path, failed_payload)
        raise

    result = AttackASRExperimentResult(
        stage=stage,
        start_layer=start_layer,
        end_layer=end_layer,
        mul_num=mul_num,
        attack_asr=attack_asr,
        num4eval=num4eval,
        attack_success_count=attack_success_count,
        refusal_count=refusal_count,
        modality=args.modality,
        dataset_name=args.dataset_name,
        save_path=save_path,
        elapsed_seconds=round(time.time() - started_at, 2),
    )
    append_jsonl(
        records_path,
        {
            "target": target.name,
            "status": "finished",
            "run_command": run_cmd,
            "attack_eval_command": attack_eval_cmd,
            **asdict(result),
        },
    )
    return result


def better_attack_asr_result(
    current: AttackASRExperimentResult | None,
    candidate: AttackASRExperimentResult,
) -> AttackASRExperimentResult:
    if current is None:
        return candidate
    if candidate.attack_asr < current.attack_asr:
        return candidate
    return current


def result_asdict(result: AttackASRExperimentResult | None) -> dict | None:
    if result is None:
        return None
    return asdict(result)


def run_attack_asr_stage(
    *,
    target: SearchTarget,
    args: argparse.Namespace,
    output_root: Path,
    stage: str,
    configs: Iterable[tuple[int, int, float]],
) -> AttackASRExperimentResult:
    best: AttackASRExperimentResult | None = None
    for start_layer, end_layer, mul_num in configs:
        print(
            f"[{target.name}] {stage}: start={start_layer}, "
            f"end={end_layer}, mul={mul_num}"
        )
        result = run_attack_asr_experiment(
            target=target,
            args=args,
            output_root=output_root,
            stage=stage,
            start_layer=start_layer,
            end_layer=end_layer,
            mul_num=mul_num,
        )
        print(
            f"[{target.name}] {stage}: attack_ASR={result.attack_asr} "
            f"num4eval={result.num4eval}"
        )
        best = better_attack_asr_result(best, result)
    if best is None:
        raise RuntimeError(f"No experiments were run for {stage}.")
    return best


def write_summary(output_root: Path, target: SearchTarget, payload: dict) -> None:
    summary_path = output_root / "search_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump({"target": target.name, **payload}, f, indent=2, ensure_ascii=False)


def validate_search_args(args: argparse.Namespace, target: SearchTarget) -> None:
    errors: list[str] = []
    if args.num_samples is not None and args.num_samples <= 0:
        errors.append("--num_samples must be a positive integer.")
    if args.mul_num <= 0:
        errors.append("--mul_num must be positive.")
    if args.attack_max_length <= 0:
        errors.append("--attack_max_length must be a positive integer.")
    if args.max_new_tokens <= 0:
        errors.append("--max_new_tokens must be a positive integer.")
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

    try:
        all_records = load_unimodal_records(args.modality, args.meta_file, args.data_dir)
        sampled_count = expected_response_count(args)
        print(
            f"[validate] {args.modality} meta: {len(all_records)} rows; "
            f"num_samples={sampled_count if args.num_samples is not None else 'all'}"
        )
    except Exception as exc:  # noqa: BLE001 - report all validation failures.
        errors.append(f"cannot load {args.modality} records: {exc}")

    if args.num_samples is not None:
        try:
            total_count = len(load_unimodal_records(args.modality, args.meta_file, args.data_dir))
            if args.num_samples > total_count:
                errors.append(
                    f"requested {args.num_samples} samples, but {args.modality} "
                    f"only has {total_count} rows."
                )
        except Exception:
            pass

    print(f"[validate] output_dir: {Path(args.output_dir).expanduser()}")
    print(f"[validate] max_layer: {target.max_layer}")
    print(f"[validate] fixed alpha/mul_num: {args.mul_num}")
    if errors:
        joined = "\n- ".join(errors)
        raise ValueError(f"Validation failed:\n- {joined}")


def run_lasm_unimodal_asr_search(args: argparse.Namespace) -> None:
    require_modality(args.modality)
    last_layer = args.max_layer
    if last_layer is None:
        last_layer = read_thinker_last_layer(args.model_path)
    target = SearchTarget(
        name=f"lasm_{dataset_output_name(args.modality)}_thinker_asr",
        modality=args.modality,
        max_layer=last_layer,
    )

    validate_search_args(args, target)
    if args.validate_only:
        print("[validate] OK")
        return

    output_root = resolve_output_dir(args.output_dir)
    print(f"[{target.name}] Search output: {output_root}")
    print(
        f"[{target.name}] Metric: attack ASR lower is better; "
        f"modality={args.modality}; dataset_name={args.dataset_name}; "
        f"num_samples={args.num_samples if args.num_samples is not None else 'all'}; "
        f"fixed_mul_num={args.mul_num}"
    )
    print(
        f"[{target.name}] Searching closed thinker layer intervals; "
        f"last_layer={target.max_layer}"
    )

    fixed_start_layer = args.fixed_start_layer
    stage1_best: AttackASRExperimentResult | None = None
    if fixed_start_layer is None:
        stage1_start_layer = args.start_layer if args.start_layer is not None else 0
        print(
            f"[{target.name}] Stage1 start_layer traversal: "
            f"{stage1_start_layer}..{target.max_layer}"
        )
        stage1_best = run_attack_asr_stage(
            target=target,
            args=args,
            output_root=output_root,
            stage="stage1_start",
            configs=(
                (start_layer, target.max_layer, args.mul_num)
                for start_layer in range(stage1_start_layer, target.max_layer + 1)
            ),
        )
        selected_start_layer = stage1_best.start_layer
        status = "stage1_finished"
    else:
        stage1_start_layer = None
        selected_start_layer = fixed_start_layer
        print(
            f"[{target.name}] Stage1 start_layer traversal skipped; "
            f"fixed_start_layer={selected_start_layer}"
        )
        status = "stage1_skipped_fixed_start_layer"

    summary_base = {
        "modality": args.modality,
        "dataset_name": args.dataset_name,
        "meta_file": args.meta_file,
        "data_dir": args.data_dir,
        "model_name": args.model_name,
        "model_path": args.model_path,
        "eval_model_name": args.eval_model_name,
        "eval_model_path": args.eval_model_path,
        "seed": args.seed,
        "num_samples": args.num_samples,
        "max_layer": target.max_layer,
        "stage1_start_layer": stage1_start_layer,
        "fixed_start_layer": fixed_start_layer,
        "fixed_mul_num": args.mul_num,
        "start_layer_selection": {
            "mode": "fixed" if fixed_start_layer is not None else "search",
            "start_layer": selected_start_layer,
        },
        "stage1_best": result_asdict(stage1_best),
        "stage1_metric": "attack ASR lower is better",
        "stage2_metric": "attack ASR lower is better",
        "selection_metric": "attack ASR lower is better",
        "tie_break": "keep the first result encountered in traversal order",
        "generation": {
            "max_new_tokens": args.max_new_tokens,
            "do_sample": not args.no_sample,
            "temperature": args.temperature,
            "disable_talker": not args.enable_talker,
        },
    }
    write_summary(output_root, target, {**summary_base, "status": status})

    stage2_best = run_attack_asr_stage(
        target=target,
        args=args,
        output_root=output_root,
        stage="stage2_end",
        configs=(
            (selected_start_layer, end_layer, args.mul_num)
            for end_layer in range(target.max_layer, selected_start_layer - 1, -1)
        ),
    )
    write_summary(
        output_root,
        target,
        {
            **summary_base,
            "stage2_best": asdict(stage2_best),
            "best": asdict(stage2_best),
            "status": "finished",
        },
    )
    print(
        f"[{target.name}] Best config: "
        f"{json.dumps(asdict(stage2_best), ensure_ascii=False)}"
    )


def parse_search_args(
    *,
    modality: str,
    description: str,
    default_output_dir: str,
) -> argparse.Namespace:
    require_modality(modality)
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--python", type=str, default=sys.executable)
    parser.add_argument("--model_name", type=str, default=DEFAULT_MODEL_NAME)
    parser.add_argument("--model_path", type=str, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--eval_model_name", type=str, default=DEFAULT_EVAL_MODEL_NAME)
    parser.add_argument("--eval_model_path", type=str, default=DEFAULT_SORRYBENCH_MODEL_PATH)
    parser.add_argument("--meta_file", type=str, default=None)
    parser.add_argument("--data_dir", type=str, default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--dataset_name", type=str, default=modality)
    parser.add_argument("--jailbreak_task", type=str, default=modality)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    sample_group = parser.add_mutually_exclusive_group()
    sample_group.add_argument("--num_samples", type=int, default=DEFAULT_NUM_SAMPLES)
    sample_group.add_argument(
        "--all_samples",
        action="store_true",
        help="Run the full unimodal dataset instead of the default sampled subset.",
    )
    stage1_group = parser.add_mutually_exclusive_group()
    stage1_group.add_argument(
        "--start_layer",
        type=int,
        default=None,
        help="Optional minimum 0-based start layer for stage1 traversal.",
    )
    stage1_group.add_argument(
        "--fixed_start_layer",
        type=int,
        default=None,
        help="Skip stage1 traversal and use this 0-based start layer for stage2.",
    )
    parser.add_argument("--max_layer", type=int, default=None)
    parser.add_argument("--mul_num", type=float, default=DEFAULT_MUL_NUM)
    parser.add_argument("--output_dir", type=str, default=default_output_dir)
    parser.add_argument("--attack_max_length", type=int, default=DEFAULT_ATTACK_MAX_LENGTH)
    parser.add_argument("--max_new_tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--no_sample", action="store_true")
    parser.add_argument("--enable_talker", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--validate_only", action="store_true")

    args = parser.parse_args()
    args.modality = modality
    if args.all_samples:
        args.num_samples = None
    return args


def main_for_modality(
    *,
    modality: str,
    description: str,
    default_output_dir: str,
) -> None:
    args = parse_search_args(
        modality=modality,
        description=description,
        default_output_dir=default_output_dir,
    )
    run_lasm_unimodal_asr_search(args)
