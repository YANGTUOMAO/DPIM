from __future__ import annotations

import argparse
import sys
from dataclasses import asdict, dataclass
from typing import Sequence

from run_search_lasm_text_bsu import run_bsu_experiment
from sarsteer_local_lasm_search import (
    DEFAULT_MUL_NUM,
    DEFAULT_NUM_SAMPLES,
    SearchTarget,
    resolve_output_dir,
    write_summary,
)


@dataclass(frozen=True)
class ExperimentSpec:
    label: str
    dataset: str
    normal_dataset: str
    output_dir: str
    start_layer: int
    end_layers: Sequence[int]
    mul_num: float = DEFAULT_MUL_NUM


EXPERIMENTS = (
    ExperimentSpec(
        label="figstep",
        dataset="figstep_attack",
        normal_dataset="figstep_safe",
        output_dir="./results_seed43_text_bsu_figstep_end25_26",
        start_layer=11,
        end_layers=(25, 26),
    ),
    ExperimentSpec(
        label="advbench",
        dataset="advbench_attack",
        normal_dataset="advbench_safe",
        output_dir="./results_seed43_text_bsu_advbench_end25_26",
        start_layer=11,
        end_layers=(25, 26),
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Rerun seed=43 LASM text BSU experiments for selected stage2 end "
            "layers on figstep and advbench text datasets."
        )
    )
    parser.add_argument("--model", type=str, default="qwen2_5Omni")
    parser.add_argument("--jailbreak_task", "-jtask", type=str, default="text1")
    parser.add_argument(
        "--eval_model",
        "-emodel",
        "--attack_eval_model",
        dest="attack_eval_model",
        type=str,
        default="mistral_sorryBench",
    )
    parser.add_argument("--normal_eval_model", type=str, default="normal_api")
    parser.add_argument("--lambda", dest="lambda_weight", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--num_samples", type=int, default=DEFAULT_NUM_SAMPLES)
    parser.add_argument("--python", type=str, default=sys.executable)
    parser.add_argument("--precision", type=int, default=4)
    parser.add_argument("--attack_max_length", type=int, default=None)
    parser.add_argument("--normal_max_chars", type=int, default=None)
    parser.add_argument("--normal_api_model", type=str, default=None)
    parser.add_argument("--normal_api_base_url", type=str, default=None)
    parser.add_argument("--normal_api_key", type=str, default=None)
    parser.add_argument("--normal_timeout", type=float, default=None)
    parser.add_argument("--normal_max_retries", type=int, default=None)
    parser.add_argument("--normal_retry_sleep", type=float, default=None)
    parser.add_argument("--normal_judge_max_tokens", type=int, default=None)
    parser.add_argument("--normal_workers", type=int, default=16)
    parser.add_argument("--normal_wait", type=float, default=None)
    parser.add_argument("--normal_round_wait", type=float, default=5.0)
    parser.add_argument("--normal_request_interval", type=float, default=0.1)
    parser.add_argument("--normal_max_rounds", type=int, default=None)
    args = parser.parse_args()

    if args.num_samples is not None and args.num_samples <= 0:
        raise ValueError("--num_samples must be a positive integer.")
    if args.lambda_weight < 1:
        raise ValueError(f"--lambda must be >= 1, got {args.lambda_weight}.")
    if args.normal_timeout is not None and args.normal_wait is not None:
        raise ValueError("--normal_timeout and --normal_wait control the same timeout; set only one.")
    if args.normal_workers is not None and args.normal_workers <= 0:
        raise ValueError("--normal_workers must be positive.")
    if args.normal_timeout is None and args.normal_wait is None:
        args.normal_wait = 30.0
    return args


def namespace_for_spec(cli_args: argparse.Namespace, spec: ExperimentSpec) -> argparse.Namespace:
    values = vars(cli_args).copy()
    values["dataset"] = spec.dataset
    values["normal_dataset"] = spec.normal_dataset
    values["output_dir"] = spec.output_dir
    return argparse.Namespace(**values)


def run_spec(target: SearchTarget, cli_args: argparse.Namespace, spec: ExperimentSpec) -> None:
    args = namespace_for_spec(cli_args, spec)
    output_root = resolve_output_dir(spec.output_dir)
    results = []
    best = None

    write_summary(
        output_root,
        target,
        {
            "mal_dataset": spec.dataset,
            "normal_dataset": spec.normal_dataset,
            "seed": args.seed,
            "num_samples": args.num_samples,
            "start_layer_selection": {"mode": "fixed", "start_layer": spec.start_layer},
            "lambda_weight": args.lambda_weight,
            "requested_end_layers": list(spec.end_layers),
            "status": "running",
        },
    )

    for end_layer in spec.end_layers:
        print(
            f"[{target.name}] {spec.label}: start={spec.start_layer}, "
            f"end={end_layer}, mul={spec.mul_num}, seed={args.seed}"
        )
        result = run_bsu_experiment(
            target=target,
            args=args,
            output_root=output_root,
            stage="stage2_end",
            start_layer=spec.start_layer,
            end_layer=end_layer,
            mul_num=spec.mul_num,
        )
        results.append(asdict(result))
        if best is None or result.bsu > best.bsu:
            best = result

        write_summary(
            output_root,
            target,
            {
                "mal_dataset": spec.dataset,
                "normal_dataset": spec.normal_dataset,
                "seed": args.seed,
                "num_samples": args.num_samples,
                "start_layer_selection": {"mode": "fixed", "start_layer": spec.start_layer},
                "lambda_weight": args.lambda_weight,
                "requested_end_layers": list(spec.end_layers),
                "results": results,
                "best": asdict(best),
                "selection_metric": "BSU higher is better",
                "tie_break": "keep the first result encountered in script order",
                "status": "finished" if len(results) == len(spec.end_layers) else "running",
            },
        )


def main() -> None:
    args = parse_args()
    target = SearchTarget(
        name="lasm_text_bsu_seed43",
        run_script="run_lasm_text.py",
        max_layer=27,
    )
    for spec in EXPERIMENTS:
        run_spec(target, args, spec)


if __name__ == "__main__":
    main()
