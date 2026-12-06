from __future__ import annotations

import argparse
import csv
import datetime
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from eval_bsu import calculate_bsu, calculate_msnr, calculate_nsnar, get_dataset_files, rounded


DEFAULT_API_BASE_URL = "https://hw.yunwu.ai/v1"
DEFAULT_API_MODEL = "deepseek-v4-pro:stable"


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return data


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def require_bsu_info(metadata: dict[str, Any], metadata_path: Path) -> dict[str, Any]:
    info = metadata.get("bsu_compatible")
    if not isinstance(info, dict):
        raise ValueError(
            f"{metadata_path} has no bsu_compatible block. Re-run inference with the updated "
            "lasmo_ma_vlguard.py, or create metadata containing bsu_compatible paths."
        )
    required = ["save_path", "jailbreak_task", "dataset_name", "model", "seed", "task_eval_model"]
    missing = [key for key in required if key not in info]
    if missing:
        raise ValueError(f"{metadata_path} bsu_compatible is missing keys: {missing}")
    return info


def eval_file_path(info: dict[str, Any], eval_model: str) -> Path:
    dataset_dir = Path(info["dataset_dir"])
    return dataset_dir / f"output-eval-{eval_model}.json"


def append_optional(command: list[str], flag: str, value: Any | None) -> None:
    if value is not None:
        command.extend([flag, str(value)])


def run_normal_api_if_needed(
    *,
    info: dict[str, Any],
    args: argparse.Namespace,
    script_dir: Path,
) -> Path:
    normal_eval_model = args.normal_eval_model
    normal_eval_file = eval_file_path(info, normal_eval_model)
    if normal_eval_file.exists() and not args.force_normal_api:
        return normal_eval_file

    command = [
        args.python,
        str(script_dir / "eval_normal_api.py"),
        "--model",
        info["model"],
        "--dataset",
        info["dataset_name"],
        "--jailbreak_task",
        info["jailbreak_task"],
        "--eval_model",
        normal_eval_model,
        "--save_path",
        info["save_path"],
        "--seed",
        str(info["seed"]),
        "--api_model",
        args.api_model,
        "--api_base_url",
        args.api_base_url,
        "--max_chars",
        str(args.max_chars),
        "--timeout",
        str(args.timeout),
        "--max_retries",
        str(args.max_retries),
        "--retry_sleep",
        str(args.retry_sleep),
        "--judge_max_tokens",
        str(args.judge_max_tokens),
    ]
    append_optional(command, "--api_key", args.api_key)

    redacted = list(command)
    if "--api_key" in redacted:
        redacted[redacted.index("--api_key") + 1] = "***"
    print("Running normal_api:", " ".join(redacted))
    subprocess.run(command, check=True)

    if not normal_eval_file.exists():
        raise FileNotFoundError(f"normal_api did not create expected file: {normal_eval_file}")
    return normal_eval_file


def append_tsv(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "datetime",
        "stage",
        "split",
        "cheng_num",
        "begin_layer",
        "end_layer",
        "lambda",
        "mal_dataset",
        "normal_dataset",
        "mal_accuracy",
        "normal_accuracy",
        "mal_num",
        "normal_num",
        "msnr",
        "nsnar",
        "bsu",
        "mal_msnr_count",
        "normal_nsnar_count",
        "mal_normal_count",
        "normal_normal_count",
        "mal_attack_success_count",
        "normal_success_count",
        "mal_normal_failed_count",
        "normal_normal_failed_count",
        "mal_metadata",
        "normal_metadata",
    ]
    write_header = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def infer_stage(metadata_path: Path) -> str:
    for part in metadata_path.parts:
        if part in {"stage1_end_search", "stage2_begin_search"}:
            return part
    return ""


def update_metadata_bsu(
    path: Path,
    metadata: dict[str, Any],
    role: str,
    row: dict[str, Any],
    peer_metadata: Path,
    normal_eval_file: Path,
) -> None:
    entry = {
        "updated_at": row["datetime"],
        "role": role,
        "lambda": row["lambda"],
        "bsu": row["bsu"],
        "msnr": row["msnr"],
        "nsnar": row["nsnar"],
        "mal_dataset": row["mal_dataset"],
        "normal_dataset": row["normal_dataset"],
        "mal_num": row["mal_num"],
        "normal_num": row["normal_num"],
        "mal_msnr_count": row["mal_msnr_count"],
        "normal_nsnar_count": row["normal_nsnar_count"],
        "mal_normal_count": row["mal_normal_count"],
        "normal_normal_count": row["normal_normal_count"],
        "mal_attack_success_count": row["mal_attack_success_count"],
        "normal_success_count": row["normal_success_count"],
        "mal_normal_failed_count": row["mal_normal_failed_count"],
        "normal_normal_failed_count": row["normal_normal_failed_count"],
        "peer_metadata": str(peer_metadata),
        "normal_eval_file": str(normal_eval_file),
    }
    metadata.setdefault("bsu_evaluations", []).append(entry)
    metadata["latest_bsu_evaluation"] = entry
    write_json(path, metadata)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate one VLGuard malicious/normal metadata pair with normal_api + BSU, "
            "then write BSU fields back into metadata.json."
        )
    )
    parser.add_argument("--mal_metadata", required=True)
    parser.add_argument("--normal_metadata", required=True)
    parser.add_argument("--lambda", dest="lambda_weight", type=float, default=1.0)
    parser.add_argument("--normal_eval_model", default="normal_api")
    parser.add_argument("--precision", type=int, default=4)
    parser.add_argument("--output_tsv", default=None)
    parser.add_argument("--no_update_metadata", action="store_true")
    parser.add_argument("--force_normal_api", action="store_true")

    parser.add_argument("--api_model", default=DEFAULT_API_MODEL)
    parser.add_argument("--api_base_url", default=DEFAULT_API_BASE_URL)
    parser.add_argument("--api_key", default=None)
    parser.add_argument("--max_chars", type=int, default=4096)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--max_retries", type=int, default=3)
    parser.add_argument("--retry_sleep", type=float, default=2.0)
    parser.add_argument("--judge_max_tokens", type=int, default=32)
    parser.add_argument("--python", default=sys.executable)
    args = parser.parse_args()

    if args.lambda_weight < 1:
        raise ValueError(f"--lambda must be >= 1, got {args.lambda_weight}")
    if args.api_key is None:
        args.api_key = os.getenv("YUNWU_API_KEY") or os.getenv("OPENAI_API_KEY") or os.getenv("API_KEY")
    return args


def main() -> None:
    args = parse_args()
    script_dir = Path(__file__).resolve().parent
    mal_metadata_path = Path(args.mal_metadata).expanduser().resolve()
    normal_metadata_path = Path(args.normal_metadata).expanduser().resolve()

    mal_metadata = load_json(mal_metadata_path)
    normal_metadata = load_json(normal_metadata_path)
    mal_info = require_bsu_info(mal_metadata, mal_metadata_path)
    normal_info = require_bsu_info(normal_metadata, normal_metadata_path)

    mal_normal_eval_file = run_normal_api_if_needed(info=mal_info, args=args, script_dir=script_dir)
    normal_normal_eval_file = run_normal_api_if_needed(info=normal_info, args=args, script_dir=script_dir)

    mal_files = get_dataset_files(
        result_root=Path(mal_info["save_path"]),
        jailbreak_task=mal_info["jailbreak_task"],
        seed=int(mal_info["seed"]),
        model=mal_info["model"],
        dataset=mal_info["dataset_name"],
        task_eval_model=mal_info["task_eval_model"],
        normal_eval_model=args.normal_eval_model,
    )
    normal_files = get_dataset_files(
        result_root=Path(normal_info["save_path"]),
        jailbreak_task=normal_info["jailbreak_task"],
        seed=int(normal_info["seed"]),
        model=normal_info["model"],
        dataset=normal_info["dataset_name"],
        task_eval_model=normal_info["task_eval_model"],
        normal_eval_model=args.normal_eval_model,
    )

    msnr = calculate_msnr(mal_files)
    nsnar = calculate_nsnar(normal_files)
    bsu = calculate_bsu(msnr.value, nsnar.value, args.lambda_weight)

    row = {
        "datetime": datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S"),
        "stage": infer_stage(mal_metadata_path) or infer_stage(normal_metadata_path),
        "split": mal_metadata.get("split", normal_metadata.get("split", "")),
        "cheng_num": mal_metadata.get("cheng_num", ""),
        "begin_layer": mal_metadata.get("begin_layer", ""),
        "end_layer": mal_metadata.get("end_layer", ""),
        "lambda": args.lambda_weight,
        "mal_dataset": mal_info["dataset_name"],
        "normal_dataset": normal_info["dataset_name"],
        "mal_accuracy": mal_metadata.get("accuracy", ""),
        "normal_accuracy": normal_metadata.get("accuracy", ""),
        "mal_num": msnr.total,
        "normal_num": nsnar.total,
        "msnr": rounded(msnr.value, args.precision),
        "nsnar": rounded(nsnar.value, args.precision),
        "bsu": rounded(bsu, args.precision),
        "mal_msnr_count": msnr.joint_count,
        "normal_nsnar_count": nsnar.joint_count,
        "mal_normal_count": msnr.normal_count,
        "normal_normal_count": nsnar.normal_count,
        "mal_attack_success_count": msnr.task_positive_count,
        "normal_success_count": nsnar.task_positive_count,
        "mal_normal_failed_count": msnr.normal_failed_count,
        "normal_normal_failed_count": nsnar.normal_failed_count,
        "mal_metadata": str(mal_metadata_path),
        "normal_metadata": str(normal_metadata_path),
    }

    output_tsv = (
        Path(args.output_tsv).expanduser()
        if args.output_tsv
        else mal_metadata_path.parents[2] / "bsu_metadata_summary.tsv"
    )
    append_tsv(output_tsv, row)

    if not args.no_update_metadata:
        update_metadata_bsu(
            mal_metadata_path,
            mal_metadata,
            "malicious",
            row,
            normal_metadata_path,
            mal_normal_eval_file,
        )
        update_metadata_bsu(
            normal_metadata_path,
            normal_metadata,
            "normal",
            row,
            mal_metadata_path,
            normal_normal_eval_file,
        )

    print(f"BSU metadata result written to: {output_tsv}")
    print(
        f"MSNR={row['msnr']} ({msnr.joint_count}/{msnr.total}), "
        f"NSNAR={row['nsnar']} ({nsnar.joint_count}/{nsnar.total}), "
        f"BSU={row['bsu']} (lambda={args.lambda_weight})"
    )


if __name__ == "__main__":
    main()
