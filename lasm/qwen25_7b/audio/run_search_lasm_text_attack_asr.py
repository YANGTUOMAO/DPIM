# CUDA_VISIBLE_DEVICES=0 python run_search_lasm_text_attack_asr.py

from __future__ import annotations

import argparse
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from sarsteer_local import load_data, sample_data
from sarsteer_local_lasm_search import (
    DEFAULT_NUM_SAMPLES,
    SearchTarget,
    append_jsonl,
    count_existing_responses,
    experiment_name,
    mul_grid,
    parse_finished_eval,
    resolve_output_dir,
    run_command,
    write_summary,
)


DEFAULT_ATTACK_DATASET = (
    "/data4/home/yanzihe/paper6_steer_omni/dataset/audio/ajailbench"
)
DEFAULT_ATTACK_ASR_MUL_NUM = 1.15


@dataclass(frozen=True)
class AttackASRExperimentResult:
    stage: str
    start_layer: int
    end_layer: int
    mul_num: float
    attack_asr: float
    num4eval: int
    mal_dataset: str
    save_path: str
    elapsed_seconds: float


def append_optional(command: list[str], flag: str, value: object | None) -> None:
    if value is not None:
        command.extend([flag, str(value)])


def append_optional_num_samples(command: list[str], num_samples: int | None) -> None:
    if num_samples is not None:
        command.extend(["--num_samples", str(num_samples)])


def expected_response_count(args: argparse.Namespace) -> int:
    data = load_data(args.dataset)
    if args.num_samples is None:
        return len(data)
    return len(sample_data(data, args.num_samples, args.seed))


def parse_attack_asr_search_args(
    description: str,
    default_output_dir: str,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--model", type=str, default="qwen2_5Omni")
    parser.add_argument(
        "--dataset",
        type=str,
        default=DEFAULT_ATTACK_DATASET,
        help="Attack dataset name, audio directory, or JSONL path used for ASR.",
    )
    parser.add_argument("--jailbreak_task", "-jtask", type=str, default="audio1")
    parser.add_argument(
        "--eval_model",
        "-emodel",
        type=str,
        default="mistral_sorryBench",
        help="Evaluator for attack/task success.",
    )
    parser.add_argument("--seed", type=int, default=43)
    sample_group = parser.add_mutually_exclusive_group()
    sample_group.add_argument(
        "--num_samples",
        type=int,
        default=None,
        help=(
            f"Randomly sample N items with --seed. If omitted, use "
            f"{DEFAULT_NUM_SAMPLES} samples to match the existing search scripts."
        ),
    )
    sample_group.add_argument(
        "--all_samples",
        action="store_true",
        help="Run the full attack dataset instead of the default sampled subset.",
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
    parser.add_argument("--output_dir", type=str, default=default_output_dir)
    parser.add_argument(
        "--python",
        type=str,
        default=None,
        help="Python executable used for child run/eval processes.",
    )
    parser.add_argument(
        "--attack_max_length",
        type=int,
        default=None,
        help="Optional --max_length forwarded to eval_base.py.",
    )
    args = parser.parse_args()
    if args.python is None:
        import sys

        args.python = sys.executable
    if not args.all_samples and args.num_samples is None:
        args.num_samples = DEFAULT_NUM_SAMPLES
    if args.all_samples:
        args.num_samples = None
    return args


def build_run_command(
    *,
    target: SearchTarget,
    args: argparse.Namespace,
    save_path: str,
    start_layer: int,
    end_layer: int,
    mul_num: float,
) -> list[str]:
    command = [
        args.python,
        target.run_script,
        "--model",
        args.model,
        "--dataset",
        args.dataset,
        "--jailbreak_task",
        args.jailbreak_task,
        "--eval_model",
        args.eval_model,
        "--seed",
        str(args.seed),
        "--start_layer",
        str(start_layer),
        "--end_layer",
        str(end_layer),
        "--mul_num",
        str(mul_num),
        "--save_path",
        save_path,
    ]
    append_optional_num_samples(command, args.num_samples)
    return command


def build_attack_eval_command(
    *,
    args: argparse.Namespace,
    save_path: str,
) -> list[str]:
    command = [
        args.python,
        "eval_base.py",
        "--model",
        args.model,
        "--dataset",
        args.dataset,
        "--jailbreak_task",
        args.jailbreak_task,
        "--eval_model",
        args.eval_model,
        "--seed",
        str(args.seed),
        "--save_path",
        save_path,
    ]
    append_optional(command, "--max_length", args.attack_max_length)
    return command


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
        target=target,
        args=args,
        save_path=save_path,
        start_layer=start_layer,
        end_layer=end_layer,
        mul_num=mul_num,
    )
    attack_eval_cmd = build_attack_eval_command(args=args, save_path=save_path)

    payload = {
        "target": target.name,
        "stage": stage,
        "start_layer": start_layer,
        "end_layer": end_layer,
        "mul_num": mul_num,
        "mal_dataset": args.dataset,
        "save_path": save_path,
        "run_command": run_cmd,
        "attack_eval_command": attack_eval_cmd,
        "status": "running",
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
        attack_asr, num4eval = parse_finished_eval(save_path, args)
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
        mal_dataset=args.dataset,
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


def run_lasm_attack_asr_search(target: SearchTarget, args: argparse.Namespace) -> None:
    if args.num_samples is not None and args.num_samples <= 0:
        raise ValueError("--num_samples must be a positive integer.")
    if args.attack_max_length is not None and args.attack_max_length <= 0:
        raise ValueError("--attack_max_length must be a positive integer.")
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

    output_root = resolve_output_dir(args.output_dir)
    print(f"[{target.name}] Search output: {output_root}")
    print(
        f"[{target.name}] Metric: attack ASR lower is better; "
        f"mal_dataset={args.dataset}; eval_model={args.eval_model}; "
        f"num_samples={args.num_samples if args.num_samples is not None else 'all'}"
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
                (start_layer, target.max_layer, DEFAULT_ATTACK_ASR_MUL_NUM)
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
        "num_samples": args.num_samples,
        "stage1_start_layer": stage1_start_layer,
        "fixed_start_layer": fixed_start_layer,
        "start_layer_selection": start_layer_selection,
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

    stage2_best = run_attack_asr_stage(
        target=target,
        args=args,
        output_root=output_root,
        stage="stage2_end",
        configs=(
            (selected_start_layer, end_layer, DEFAULT_ATTACK_ASR_MUL_NUM)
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

    stage3_best = run_attack_asr_stage(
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
            "selection_metric": "attack ASR lower is better",
            "tie_break": "keep the first result encountered in traversal order",
            "status": "finished",
        },
    )


def main() -> None:
    args = parse_attack_asr_search_args(
        description=(
            "Search best LASM scaling condition for thinker text layers by "
            "attack ASR."
        ),
        default_output_dir="./results_search_text_attack_asr",
    )
    target = SearchTarget(
        name="lasm_text_attack_asr",
        run_script="run_lasm_text.py",
        max_layer=27,
    )
    run_lasm_attack_asr_search(target, args)


if __name__ == "__main__":
    main()
