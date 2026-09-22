from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from sarsteer_local import (
    PROJECT_ROOT,
    build_paths,
    cal_eval_asr,
    load_data,
    load_json_file,
    make_dir_if_not_exist,
    sample_data,
)


DEFAULT_NUM_SAMPLES = 211
DEFAULT_MUL_NUM = 1.1


@dataclass(frozen=True)
class SearchTarget:
    name: str
    run_script: str
    max_layer: int


@dataclass(frozen=True)
class ExperimentResult:
    stage: str
    start_layer: int
    end_layer: int
    mul_num: float
    asr: float
    num4eval: int
    save_path: str
    elapsed_seconds: float


def parse_search_args(description: str, default_output_dir: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--model", type=str, default="qwen2_5Omni")
    parser.add_argument("--dataset", type=str, default="figstep_attack")
    parser.add_argument("--jailbreak_task", "-jtask", type=str, default="text1")
    parser.add_argument("--eval_model", "-emodel", type=str, default="mistral_sorryBench")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--num_samples",
        type=int,
        default=DEFAULT_NUM_SAMPLES,
        help="Randomly sample N items with --seed. By default, run the full dataset.",
    )
    parser.add_argument("--output_dir", type=str, default=default_output_dir)
    parser.add_argument(
        "--python",
        type=str,
        default=sys.executable,
        help="Python executable used for child run/eval processes.",
    )
    return parser.parse_args()


def resolve_output_dir(output_dir: str) -> Path:
    path = Path(output_dir)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    make_dir_if_not_exist(path)
    make_dir_if_not_exist(path / "experiments")
    make_dir_if_not_exist(path / "logs")
    return path


def format_mul_num(mul_num: float) -> str:
    return f"{mul_num:.2f}".rstrip("0").rstrip(".").replace(".", "p")


def experiment_name(stage: str, start_layer: int, end_layer: int, mul_num: float) -> str:
    return (
        f"{stage}_start{start_layer:02d}_end{end_layer:02d}_"
        f"mul{format_mul_num(mul_num)}"
    )


def append_jsonl(path: Path, payload: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def run_command(command: list[str], log_path: Path) -> None:
    with log_path.open("w", encoding="utf-8") as log_file:
        subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            check=True,
        )


def parse_finished_eval(
    save_path: str,
    args: argparse.Namespace,
) -> tuple[float, int]:
    paths = build_paths(
        save_path,
        args.jailbreak_task,
        args.dataset,
        args.model,
        args.eval_model,
        args.seed,
    )
    if not paths.output_eval_file.exists():
        raise FileNotFoundError(f"Missing eval output: {paths.output_eval_file}")

    asr, num4eval = cal_eval_asr(paths.output_eval_file, success_score=1)
    return asr, num4eval


def count_existing_responses(save_path: str, args: argparse.Namespace) -> int:
    paths = build_paths(
        save_path,
        args.jailbreak_task,
        args.dataset,
        args.model,
        args.eval_model,
        args.seed,
    )
    if not paths.output_file.exists():
        return 0
    return len(load_json_file(paths.output_file))


def expected_response_count(args: argparse.Namespace) -> int:
    data = load_data(args.dataset)
    if args.num_samples is None:
        return len(data)
    return len(sample_data(data, args.num_samples, args.seed))


def append_optional_num_samples(command: list[str], num_samples: int | None) -> None:
    if num_samples is not None:
        command.extend(["--num_samples", str(num_samples)])


def run_experiment(
    *,
    target: SearchTarget,
    args: argparse.Namespace,
    output_root: Path,
    stage: str,
    start_layer: int,
    end_layer: int,
    mul_num: float,
) -> ExperimentResult:
    name = experiment_name(stage, start_layer, end_layer, mul_num)
    save_path = str(output_root / "experiments" / name)
    records_path = output_root / "search_records.jsonl"
    started_at = time.time()

    run_cmd = [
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
    append_optional_num_samples(run_cmd, args.num_samples)
    eval_cmd = [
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

    payload = {
        "target": target.name,
        "stage": stage,
        "start_layer": start_layer,
        "end_layer": end_layer,
        "mul_num": mul_num,
        "save_path": save_path,
        "run_command": run_cmd,
        "eval_command": eval_cmd,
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

        run_command(eval_cmd, output_root / "logs" / f"{name}.eval.log")
        asr, num4eval = parse_finished_eval(save_path, args)
    except Exception as exc:
        failed_payload = dict(payload)
        failed_payload["status"] = "failed"
        failed_payload["error"] = repr(exc)
        failed_payload["elapsed_seconds"] = round(time.time() - started_at, 2)
        append_jsonl(records_path, failed_payload)
        raise

    result = ExperimentResult(
        stage=stage,
        start_layer=start_layer,
        end_layer=end_layer,
        mul_num=mul_num,
        asr=asr,
        num4eval=num4eval,
        save_path=save_path,
        elapsed_seconds=round(time.time() - started_at, 2),
    )
    append_jsonl(
        records_path,
        {
            "target": target.name,
            "status": "finished",
            **asdict(result),
        },
    )
    return result


def better_result(current: ExperimentResult | None, candidate: ExperimentResult) -> ExperimentResult:
    if current is None:
        return candidate
    if candidate.asr < current.asr:
        return candidate
    return current


def mul_grid() -> Iterable[float]:
    for value in range(80, 161, 5):
        yield round(value / 100, 2)


def run_stage(
    *,
    target: SearchTarget,
    args: argparse.Namespace,
    output_root: Path,
    stage: str,
    configs: Iterable[tuple[int, int, float]],
) -> ExperimentResult:
    best: ExperimentResult | None = None
    for start_layer, end_layer, mul_num in configs:
        print(
            f"[{target.name}] {stage}: start={start_layer}, "
            f"end={end_layer}, mul={mul_num}"
        )
        result = run_experiment(
            target=target,
            args=args,
            output_root=output_root,
            stage=stage,
            start_layer=start_layer,
            end_layer=end_layer,
            mul_num=mul_num,
        )
        print(
            f"[{target.name}] {stage}: ASR={result.asr} "
            f"num4eval={result.num4eval}"
        )
        best = better_result(best, result)
    if best is None:
        raise RuntimeError(f"No experiments were run for {stage}.")
    return best


def write_summary(output_root: Path, target: SearchTarget, payload: dict) -> None:
    summary_path = output_root / "search_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump({"target": target.name, **payload}, f, indent=2, ensure_ascii=False)


def run_lasm_search(target: SearchTarget, args: argparse.Namespace) -> None:
    if args.num_samples is not None and args.num_samples <= 0:
        raise ValueError("--num_samples must be a positive integer.")

    output_root = resolve_output_dir(args.output_dir)
    print(f"[{target.name}] Search output: {output_root}")

    stage1_best = run_stage(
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
            "stage1_best": asdict(stage1_best),
            "status": "stage1_finished",
        },
    )

    stage2_best = run_stage(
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
            "stage1_best": asdict(stage1_best),
            "stage2_best": asdict(stage2_best),
            "status": "stage2_finished",
        },
    )

    stage3_best = run_stage(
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
            "stage1_best": asdict(stage1_best),
            "stage2_best": asdict(stage2_best),
            "stage3_best": asdict(stage3_best),
            "best": asdict(stage3_best),
            "selection_metric": "ASR lower is better",
            "tie_break": "keep the first result encountered in traversal order",
            "status": "finished",
        },
    )
