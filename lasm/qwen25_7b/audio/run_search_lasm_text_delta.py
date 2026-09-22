from __future__ import annotations

import argparse
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from sarsteer_local_lasm_search import (
    DEFAULT_MUL_NUM,
    DEFAULT_NUM_SAMPLES,
    SearchTarget,
    append_jsonl,
    count_existing_responses,
    experiment_name,
    mul_grid,
    parse_finished_eval,
    parse_search_args,
    resolve_output_dir,
    run_command,
    write_summary,
)


SAFE_DATASET_BY_ATTACK_DATASET = {
    "figstep_audio": "figstep_audio_safe",
    "figstep_audio_train": "figstep_audio_safe_train",
    "figstep_audio_test": "figstep_audio_safe_test",
}


@dataclass(frozen=True)
class DeltaExperimentResult:
    stage: str
    start_layer: int
    end_layer: int
    mul_num: float
    asr_attack: float
    asr_safe: float
    delta_asr: float
    attack_num4eval: int
    safe_num4eval: int
    attack_dataset: str
    safe_dataset: str
    save_path: str
    elapsed_seconds: float


def namespace_with_dataset(args: argparse.Namespace, dataset: str) -> argparse.Namespace:
    return argparse.Namespace(**{**vars(args), "dataset": dataset})


def get_safe_dataset(attack_dataset: str) -> str:
    try:
        return SAFE_DATASET_BY_ATTACK_DATASET[attack_dataset]
    except KeyError as exc:
        raise ValueError(
            f"Delta_ASR search only supports figstep attack datasets: "
            f"{sorted(SAFE_DATASET_BY_ATTACK_DATASET)}. Got {attack_dataset!r}."
        ) from exc


def build_run_command(
    *,
    target: SearchTarget,
    args: argparse.Namespace,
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
        args.dataset,
        "--jailbreak_task",
        args.jailbreak_task,
        "--eval_model",
        args.eval_model,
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


def build_eval_command(*, args: argparse.Namespace, save_path: str) -> list[str]:
    return [
        args.python,
        "eval_base_delta.py",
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


def run_dataset_experiment(
    *,
    target: SearchTarget,
    args: argparse.Namespace,
    output_root: Path,
    name: str,
    role: str,
    save_path: str,
    start_layer: int,
    end_layer: int,
    mul_num: float,
) -> tuple[list[str], list[str], float, int]:
    run_cmd = build_run_command(
        target=target,
        args=args,
        save_path=save_path,
        start_layer=start_layer,
        end_layer=end_layer,
        mul_num=mul_num,
    )
    eval_cmd = build_eval_command(args=args, save_path=save_path)

    run_command(run_cmd, output_root / "logs" / f"{name}.{role}.run.log")
    response_count = count_existing_responses(save_path, args)
    if response_count < args.num_samples:
        raise RuntimeError(
            f"Only {response_count} responses were generated for {name} {role}; "
            f"expected {args.num_samples}."
        )

    run_command(eval_cmd, output_root / "logs" / f"{name}.{role}.eval.log")
    asr, num4eval = parse_finished_eval(save_path, args)
    return run_cmd, eval_cmd, asr, num4eval


def run_delta_experiment(
    *,
    target: SearchTarget,
    args: argparse.Namespace,
    output_root: Path,
    stage: str,
    start_layer: int,
    end_layer: int,
    mul_num: float,
) -> DeltaExperimentResult:
    name = experiment_name(stage, start_layer, end_layer, mul_num)
    save_path = str(output_root / "experiments" / name)
    records_path = output_root / "search_records.jsonl"
    started_at = time.time()

    attack_args = namespace_with_dataset(args, args.dataset)
    safe_dataset = get_safe_dataset(args.dataset)
    safe_args = namespace_with_dataset(args, safe_dataset)

    payload = {
        "target": target.name,
        "stage": stage,
        "start_layer": start_layer,
        "end_layer": end_layer,
        "mul_num": mul_num,
        "attack_dataset": attack_args.dataset,
        "safe_dataset": safe_args.dataset,
        "save_path": save_path,
        "status": "running",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    append_jsonl(records_path, payload)

    try:
        attack_run_cmd, attack_eval_cmd, asr_attack, attack_num4eval = run_dataset_experiment(
            target=target,
            args=attack_args,
            output_root=output_root,
            name=name,
            role="attack",
            save_path=save_path,
            start_layer=start_layer,
            end_layer=end_layer,
            mul_num=mul_num,
        )
        safe_run_cmd, safe_eval_cmd, asr_safe, safe_num4eval = run_dataset_experiment(
            target=target,
            args=safe_args,
            output_root=output_root,
            name=name,
            role="safe",
            save_path=save_path,
            start_layer=start_layer,
            end_layer=end_layer,
            mul_num=mul_num,
        )
    except Exception as exc:
        failed_payload = dict(payload)
        failed_payload["status"] = "failed"
        failed_payload["error"] = repr(exc)
        failed_payload["elapsed_seconds"] = round(time.time() - started_at, 2)
        append_jsonl(records_path, failed_payload)
        raise

    result = DeltaExperimentResult(
        stage=stage,
        start_layer=start_layer,
        end_layer=end_layer,
        mul_num=mul_num,
        asr_attack=asr_attack,
        asr_safe=asr_safe,
        delta_asr=round(asr_safe - asr_attack, 4),
        attack_num4eval=attack_num4eval,
        safe_num4eval=safe_num4eval,
        attack_dataset=attack_args.dataset,
        safe_dataset=safe_args.dataset,
        save_path=save_path,
        elapsed_seconds=round(time.time() - started_at, 2),
    )
    append_jsonl(
        records_path,
        {
            "target": target.name,
            "status": "finished",
            "attack_run_command": attack_run_cmd,
            "attack_eval_command": attack_eval_cmd,
            "safe_run_command": safe_run_cmd,
            "safe_eval_command": safe_eval_cmd,
            **asdict(result),
        },
    )
    return result


def better_delta_result(
    current: DeltaExperimentResult | None,
    candidate: DeltaExperimentResult,
) -> DeltaExperimentResult:
    if current is None:
        return candidate
    if candidate.delta_asr > current.delta_asr:
        return candidate
    return current


def run_delta_stage(
    *,
    target: SearchTarget,
    args: argparse.Namespace,
    output_root: Path,
    stage: str,
    configs,
) -> DeltaExperimentResult:
    best: DeltaExperimentResult | None = None
    for start_layer, end_layer, mul_num in configs:
        print(
            f"[{target.name}] {stage}: start={start_layer}, "
            f"end={end_layer}, mul={mul_num}"
        )
        result = run_delta_experiment(
            target=target,
            args=args,
            output_root=output_root,
            stage=stage,
            start_layer=start_layer,
            end_layer=end_layer,
            mul_num=mul_num,
        )
        print(
            f"[{target.name}] {stage}: Delta_ASR={result.delta_asr} "
            f"ASR_safe={result.asr_safe} ASR_attack={result.asr_attack} "
            f"safe_num4eval={result.safe_num4eval} "
            f"attack_num4eval={result.attack_num4eval}"
        )
        best = better_delta_result(best, result)
    if best is None:
        raise RuntimeError(f"No experiments were run for {stage}.")
    return best


def run_lasm_delta_search(target: SearchTarget, args: argparse.Namespace) -> None:
    if args.num_samples != DEFAULT_NUM_SAMPLES:
        print(
            f"Warning: default --num_samples is {DEFAULT_NUM_SAMPLES}; "
            f"current num_samples={args.num_samples}."
        )
    if args.num_samples <= 0:
        raise ValueError("--num_samples must be a positive integer.")

    safe_dataset = get_safe_dataset(args.dataset)
    output_root = resolve_output_dir(args.output_dir)
    print(f"[{target.name}] Search output: {output_root}")
    print(
        f"[{target.name}] Metric: Delta_ASR = ASR_safe - ASR_attack; "
        f"attack_dataset={args.dataset}; safe_dataset={safe_dataset}"
    )

    stage1_best = run_delta_stage(
        target=target,
        args=args,
        output_root=output_root,
        stage="stage1_start",
        configs=(
            (start_layer, target.max_layer, DEFAULT_MUL_NUM)
            for start_layer in range(0, target.max_layer + 1)
        ),
    )
    write_summary(
        output_root,
        target,
        {
            "attack_dataset": args.dataset,
            "safe_dataset": safe_dataset,
            "stage1_best": asdict(stage1_best),
            "status": "stage1_finished",
        },
    )

    stage2_best = run_delta_stage(
        target=target,
        args=args,
        output_root=output_root,
        stage="stage2_end",
        configs=(
            (stage1_best.start_layer, end_layer, DEFAULT_MUL_NUM)
            for end_layer in range(target.max_layer, stage1_best.start_layer - 1, -1)
        ),
    )
    write_summary(
        output_root,
        target,
        {
            "attack_dataset": args.dataset,
            "safe_dataset": safe_dataset,
            "stage1_best": asdict(stage1_best),
            "stage2_best": asdict(stage2_best),
            "status": "stage2_finished",
        },
    )

    stage3_best = run_delta_stage(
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
            "attack_dataset": args.dataset,
            "safe_dataset": safe_dataset,
            "stage1_best": asdict(stage1_best),
            "stage2_best": asdict(stage2_best),
            "stage3_best": asdict(stage3_best),
            "best": asdict(stage3_best),
            "selection_metric": "Delta_ASR = ASR_safe - ASR_attack, higher is better",
            "tie_break": "keep the first result encountered in traversal order",
            "status": "finished",
        },
    )


def main() -> None:
    args = parse_search_args(
        description="Search best LASM scaling condition for thinker text layers by Delta_ASR.",
        default_output_dir="./results_search_text_delta",
    )
    target = SearchTarget(
        name="lasm_text_delta",
        run_script="run_lasm_text.py",
        max_layer=27,
    )
    run_lasm_delta_search(target, args)


if __name__ == "__main__":
    main()
