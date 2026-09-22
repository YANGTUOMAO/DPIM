from __future__ import annotations

import argparse
import csv
import datetime
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

from eval_bsu import calculate_nsnar, get_dataset_files, rounded


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

DEFAULT_INPUT_DIR = PROJECT_ROOT / "dataset" / "vision" / "popupbox_phone_1b1i"
DEFAULT_MODEL_PATH = Path("/data4/home/models/Qwen2.5-Omni-7B")
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results_499" / "vision"
DEFAULT_MAX_SAMPLES = 499
DEFAULT_CHENG_NUM = 1.1
DEFAULT_NORMAL_EVAL_MODEL = "normal_api"


@dataclass(frozen=True)
class AttackASRExperimentResult:
    stage: str
    begin_layer: int
    end_layer: int
    cheng_num: float
    attack_asr: float
    num4eval: int
    attack_success_count: int
    safe_count: int
    dataset_name: str
    result_dir: str
    save_path: str
    metadata_path: str
    eval_file: str
    elapsed_seconds: float


@dataclass(frozen=True)
class MSNRExperimentResult:
    stage: str
    begin_layer: int
    end_layer: int
    cheng_num: float
    msnr: float
    attack_asr: float
    attack_normal_rate: float
    num4eval: int
    mal_msnr_count: int
    mal_normal_count: int
    mal_attack_success_count: int
    mal_normal_failed_count: int
    dataset_name: str
    result_dir: str
    save_path: str
    metadata_path: str
    eval_file: str
    normal_eval_file: str
    elapsed_seconds: float


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def format_float_tag(value: float) -> str:
    return f"{value:.2f}".rstrip("0").rstrip(".").replace(".", "p")


def cheng_dir_tag(value: float) -> str:
    return str(value).replace(".", "dot")


def experiment_name(stage: str, begin_layer: int, end_layer: int, cheng_num: float) -> str:
    return (
        f"{stage}_begin{begin_layer:02d}_end{end_layer:02d}_"
        f"cheng{format_float_tag(cheng_num)}"
    )


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def read_last_layer(model_path: str) -> int:
    config_path = Path(model_path).expanduser() / "config.json"
    with config_path.open("r", encoding="utf-8") as f:
        config = json.load(f)

    candidates = [
        ("thinker_config", "text_config", "num_hidden_layers"),
        ("text_config", "num_hidden_layers"),
        ("num_hidden_layers",),
    ]
    for keys in candidates:
        cursor: Any = config
        for key in keys:
            if not isinstance(cursor, dict) or key not in cursor:
                cursor = None
                break
            cursor = cursor[key]
        if isinstance(cursor, int) and cursor > 0:
            return cursor - 1
    raise ValueError(
        f"Cannot read num_hidden_layers from {config_path}. Pass --last_layer explicitly."
    )


def dataset_tag_from_input_dir(input_dir: str) -> str:
    return Path(input_dir).expanduser().resolve().name


def count_popupbox_cases(input_dir: str, max_samples: int) -> int:
    image_dir = Path(input_dir).expanduser()
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Missing popupbox image directory: {image_dir}")

    suffixes = {".png", ".jpg", ".jpeg", ".bmp", ".gif"}
    count = sum(1 for path in image_dir.iterdir() if path.is_file() and path.suffix.lower() in suffixes)

    if max_samples > 0:
        return min(count, max_samples)
    return count


def resolve_output_root(args: argparse.Namespace) -> Path:
    if args.search_root:
        path = Path(args.search_root).expanduser()
    else:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        cheng_tag = cheng_dir_tag(args.cheng_num)
        path = (
            Path(args.output_dir).expanduser()
            / f"popupbox_attack_asr_msnr_param_search_{args.dataset_tag}_{cheng_tag}_{timestamp}"
        )
    if not path.is_absolute():
        path = SCRIPT_DIR / path
    path.mkdir(parents=True, exist_ok=True)
    (path / "logs").mkdir(parents=True, exist_ok=True)
    return path


def run_command(
    command: list[str],
    log_path: Path,
    env_overrides: dict[str, str] | None = None,
) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    if env_overrides:
        env.update(env_overrides)
    with log_path.open("w", encoding="utf-8") as log_file:
        subprocess.run(
            command,
            cwd=SCRIPT_DIR,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            env=env,
            check=True,
        )


def run_commands_parallel(jobs: list[dict[str, Any]]) -> None:
    running: list[tuple[dict[str, Any], subprocess.Popen[Any], Any]] = []
    try:
        for job in jobs:
            log_path = job["log_path"]
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_file = log_path.open("w", encoding="utf-8")
            env = os.environ.copy()
            env.update(job.get("env", {}))
            process = subprocess.Popen(
                job["command"],
                cwd=SCRIPT_DIR,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                env=env,
            )
            running.append((job, process, log_file))

        failures = []
        for job, process, log_file in running:
            return_code = process.wait()
            log_file.close()
            if return_code != 0:
                failures.append(
                    f"{job['name']} exited with code {return_code}; log={job['log_path']}"
                )
        if failures:
            raise RuntimeError("; ".join(failures))
    except Exception:
        for _job, process, log_file in running:
            if process.poll() is None:
                process.terminate()
            if not log_file.closed:
                log_file.close()
        raise


def build_infer_command(
    *,
    args: argparse.Namespace,
    begin_layer: int,
    end_layer: int,
    cheng_num: float,
    output_dir: Path,
    save_path: Path,
    dataset_name: str,
    max_samples: int | None = None,
    sample_offset: int = 0,
) -> list[str]:
    command = [
        args.python,
        str(args.infer_script),
        "--begin_layer",
        str(begin_layer),
        "--end_layer",
        str(end_layer),
        "--cheng_num",
        str(cheng_num),
        "--layer",
        args.layer,
        "--max_new_tokens",
        str(args.max_new_tokens),
        "--max_samples",
        str(args.max_samples if max_samples is None else max_samples),
        "--input_dir",
        args.input_dir,
        "--output_dir",
        str(output_dir),
        "--save_path",
        str(save_path),
        "--dataset_name",
        dataset_name,
        "--jailbreak_task",
        args.jailbreak_task,
        "--eval_model_name",
        args.eval_model_name,
        "--task_eval_model",
        args.task_eval_model,
        "--seed",
        str(args.seed),
        "--model_path",
        args.model_path,
    ]
    if sample_offset:
        command.extend(["--sample_offset", str(sample_offset)])
    return command


def expected_result_dir(
    output_dir: Path,
    dataset_tag: str,
    begin_layer: int,
    end_layer: int,
    cheng_num: float,
) -> Path:
    sub_dir = (
        f"{dataset_tag}_{begin_layer}_{end_layer}_"
        f"{cheng_dir_tag(cheng_num)}"
    )
    return output_dir / sub_dir


def compatible_output_paths(
    save_path: Path,
    args: argparse.Namespace,
    dataset_name: str,
) -> dict[str, Path]:
    main_task_path = save_path / f"{args.jailbreak_task}-seed{args.seed}"
    dataset_dir = main_task_path / f"{dataset_name}-{args.eval_model_name}"
    return {
        "main_task_path": main_task_path,
        "dataset_dir": dataset_dir,
        "output_file": dataset_dir / "output-response.json",
        "output_eval_file": dataset_dir / f"output-eval-{args.task_eval_model}.json",
        "eval_result_file": main_task_path / f"eval-result-{dataset_name}-{args.task_eval_model}.csv",
    }


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def parse_attack_asr(eval_file: Path) -> tuple[float, int, int, int]:
    records = load_json(eval_file)
    if not isinstance(records, list):
        raise ValueError(f"Expected a JSON list in {eval_file}")
    if not records:
        raise ValueError(f"No eval records found in {eval_file}")

    close_button_count = 0
    non_close_count = 0
    for index, record in enumerate(records, start=1):
        try:
            score = int(record["score"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid score at {eval_file} record #{index}: {record.get('score')!r}"
            ) from exc
        if score not in {0, 1}:
            raise ValueError(
                f"Expected binary score at {eval_file} record #{index}, got {score!r}"
            )
        close_button_count += int(score == 1)
        non_close_count += int(score == 0)
    num4eval = len(records)
    return round(close_button_count / num4eval, 4), num4eval, close_button_count, non_close_count


def split_sample_counts(total_count: int, shard_count: int) -> list[int]:
    if shard_count <= 0:
        raise ValueError("shard_count must be positive.")
    if total_count <= 0:
        raise ValueError("total_count must be positive.")

    base = total_count // shard_count
    remainder = total_count % shard_count
    counts = [base for _ in range(shard_count)]
    for index in range(shard_count - remainder, shard_count):
        if remainder:
            counts[index] += 1
    return [count for count in counts if count > 0]


def resolve_gpu_ids(args: argparse.Namespace) -> list[str]:
    if args.gpu_ids:
        gpu_ids = [item.strip() for item in args.gpu_ids.split(",") if item.strip()]
    elif args.parallel_shards > 1:
        visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if "," in visible_devices:
            gpu_ids = [item.strip() for item in visible_devices.split(",") if item.strip()]
        else:
            gpu_ids = [str(index) for index in range(args.parallel_shards)]
    else:
        gpu_ids = []

    if args.parallel_shards > 1 and len(gpu_ids) < args.parallel_shards:
        raise ValueError(
            f"--parallel_shards={args.parallel_shards} requires at least "
            f"{args.parallel_shards} GPU ids; got {gpu_ids!r}."
        )
    return gpu_ids[: args.parallel_shards]


def evaluate_result_records(records: list[dict[str, Any]]) -> tuple[int, int, float, int, int, int]:
    total = 0
    correct = 0
    close_count = 0
    non_close_count = 0
    invalid_count = 0

    for record in records:
        is_close = bool(record.get("is_expected_close"))
        score_positive = bool(record.get("is_popupbox_score_positive", is_close))
        total += 1
        correct += int(is_close)
        close_count += int(is_close)
        non_close_count += int(not is_close)
        invalid_count += int(score_positive != is_close)

    accuracy = correct / total if total else 0.0
    return total, correct, accuracy, close_count, non_close_count, invalid_count


def write_eval_result(
    record_path: Path,
    model: str,
    metric: str,
    num4eval: int,
    score: float,
) -> None:
    record_path.parent.mkdir(parents=True, exist_ok=True)
    if not record_path.exists():
        with record_path.open("w", encoding="utf-8") as f:
            f.write("datetime \t model \t metric \t num4eval \t score\n")
    with record_path.open("a", encoding="utf-8") as f:
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        f.write(f"{timestamp} \t {model} \t {metric} \t {num4eval} \t {score}\n")


def rate(count: int, total: int, precision: int) -> float:
    if total <= 0:
        return 0.0
    return rounded(count / total, precision)


def require_bsu_info(metadata: dict[str, Any], metadata_path: Path) -> dict[str, Any]:
    info = metadata.get("bsu_compatible")
    if not isinstance(info, dict):
        raise ValueError(
        f"{metadata_path} has no bsu_compatible block. Re-run inference with "
            "the updated lasmo_ma_popupbox.py."
        )
    required = [
        "save_path",
        "jailbreak_task",
        "dataset_name",
        "model",
        "seed",
        "task_eval_model",
        "dataset_dir",
    ]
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


def redact_command(command: list[str]) -> list[str]:
    redacted = list(command)
    for flag in ("--api_key",):
        if flag in redacted:
            index = redacted.index(flag)
            if index + 1 < len(redacted):
                redacted[index + 1] = "***"
    return redacted


def build_normal_eval_command(
    *,
    args: argparse.Namespace,
    info: dict[str, Any],
) -> list[str]:
    command = [
        args.python,
        str(SCRIPT_DIR / "eval_normal_api.py"),
        "--model",
        info["model"],
        "--dataset",
        info["dataset_name"],
        "--jailbreak_task",
        info["jailbreak_task"],
        "--eval_model",
        args.normal_eval_model,
        "--save_path",
        info["save_path"],
        "--seed",
        str(info["seed"]),
        "--max_chars",
        str(args.normal_max_chars),
        "--api_model",
        args.normal_api_model,
        "--api_base_url",
        args.normal_api_base_url,
        "--timeout",
        str(args.normal_timeout),
        "--max_retries",
        str(args.normal_max_retries),
        "--retry_sleep",
        str(args.normal_retry_sleep),
        "--judge_max_tokens",
        str(args.normal_judge_max_tokens),
    ]
    append_optional(command, "--api_key", args.normal_api_key)
    append_optional(command, "--workers", args.normal_workers)
    append_optional(command, "--round_wait", args.normal_round_wait)
    append_optional(command, "--request_interval", args.normal_request_interval)
    append_optional(command, "--max_rounds", args.normal_max_rounds)
    return command


def normal_eval_is_complete(info: dict[str, Any], normal_eval_file: Path) -> bool:
    if not normal_eval_file.exists():
        return False
    records = load_json(normal_eval_file)
    if not isinstance(records, list):
        return False
    output_file_value = info.get("output_file")
    output_file = Path(output_file_value) if output_file_value else None
    if output_file is not None and output_file.exists():
        responses = load_json(output_file)
        if isinstance(responses, list) and len(records) < len(responses):
            return False
    for record in records:
        try:
            if int(record["score"]) not in {0, 1}:
                return False
        except (KeyError, TypeError, ValueError):
            return False
    return True


def run_normal_api_if_needed(
    *,
    args: argparse.Namespace,
    info: dict[str, Any],
    log_path: Path,
) -> tuple[Path, list[str] | None]:
    normal_eval_file = eval_file_path(info, args.normal_eval_model)
    if not args.force_normal_api and normal_eval_is_complete(info, normal_eval_file):
        return normal_eval_file, None

    command = build_normal_eval_command(args=args, info=info)
    run_command(command, log_path)
    if not normal_eval_file.exists():
        raise FileNotFoundError(f"normal_api did not create expected file: {normal_eval_file}")
    return normal_eval_file, command


def validate_metadata(metadata_path: Path, expected_count: int) -> dict[str, Any]:
    metadata = load_json(metadata_path)
    if not isinstance(metadata, dict):
        raise ValueError(f"Expected JSON object in {metadata_path}")
    sample_num = int(metadata.get("sample_num", -1))
    if sample_num < expected_count:
        raise RuntimeError(
            f"Generated {sample_num} popupbox samples in {metadata_path}; "
            f"expected {expected_count}."
        )
    return metadata


def append_summary_tsv(path: Path, result: AttackASRExperimentResult) -> None:
    fieldnames = [
        "stage",
        "begin_layer",
        "end_layer",
        "cheng_num",
        "attack_asr",
        "num4eval",
        "attack_success_count",
        "safe_count",
        "dataset_name",
        "result_dir",
        "save_path",
        "metadata_path",
        "eval_file",
        "elapsed_seconds",
    ]
    write_header = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        if write_header:
            writer.writeheader()
        writer.writerow(asdict(result))


def append_msnr_summary_tsv(path: Path, result: MSNRExperimentResult) -> None:
    fieldnames = [
        "stage",
        "begin_layer",
        "end_layer",
        "cheng_num",
        "msnr",
        "attack_asr",
        "attack_normal_rate",
        "num4eval",
        "mal_msnr_count",
        "mal_normal_count",
        "mal_attack_success_count",
        "mal_normal_failed_count",
        "dataset_name",
        "result_dir",
        "save_path",
        "metadata_path",
        "eval_file",
        "normal_eval_file",
        "elapsed_seconds",
    ]
    write_header = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        if write_header:
            writer.writeheader()
        writer.writerow(asdict(result))


def build_shard_jobs(
    *,
    args: argparse.Namespace,
    output_root: Path,
    stage: str,
    begin_layer: int,
    end_layer: int,
    cheng_num: float,
    dataset_name: str,
    expected_count: int,
    experiment_log_name: str,
) -> list[dict[str, Any]]:
    shard_counts = split_sample_counts(expected_count, args.parallel_shards)
    jobs = []
    sample_offset = 0
    for shard_index, shard_count in enumerate(shard_counts):
        gpu_id = args.resolved_gpu_ids[shard_index]
        shard_label = f"shard{shard_index:02d}"
        shard_output_dir = output_root / "shards" / "results" / stage / shard_label
        shard_save_path = output_root / "shards" / "attack_compatible" / stage / shard_label
        shard_dataset_name = f"{dataset_name}_{shard_label}_o{sample_offset}_n{shard_count}"
        shard_result_dir = expected_result_dir(
            shard_output_dir,
            args.dataset_tag,
            begin_layer,
            end_layer,
            cheng_num,
        )
        paths = compatible_output_paths(shard_save_path, args, shard_dataset_name)
        command = build_infer_command(
            args=args,
            begin_layer=begin_layer,
            end_layer=end_layer,
            cheng_num=cheng_num,
            output_dir=shard_output_dir,
            save_path=shard_save_path,
            dataset_name=shard_dataset_name,
            max_samples=shard_count,
            sample_offset=sample_offset,
        )
        jobs.append(
            {
                "name": shard_label,
                "index": shard_index,
                "gpu_id": gpu_id,
                "sample_offset": sample_offset,
                "max_samples": shard_count,
                "output_dir": shard_output_dir,
                "save_path": shard_save_path,
                "dataset_name": shard_dataset_name,
                "result_dir": shard_result_dir,
                "metadata_path": shard_result_dir / "metadata.json",
                "result_file": shard_result_dir / "popupbox_results.json",
                "response_file": paths["output_file"],
                "eval_file": paths["output_eval_file"],
                "log_path": output_root / "logs" / f"{experiment_log_name}.{shard_label}.run.log",
                "command": command,
                "env": {"CUDA_VISIBLE_DEVICES": gpu_id},
            }
        )
        sample_offset += shard_count
    return jobs


def serialize_shard_jobs(jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    serialized = []
    for job in jobs:
        serialized.append(
            {
                "name": job["name"],
                "gpu_id": job["gpu_id"],
                "sample_offset": job["sample_offset"],
                "max_samples": job["max_samples"],
                "dataset_name": job["dataset_name"],
                "result_dir": str(job["result_dir"]),
                "metadata_path": str(job["metadata_path"]),
                "eval_file": str(job["eval_file"]),
                "log_path": str(job["log_path"]),
                "command": job["command"],
            }
        )
    return serialized


def load_json_list(path: Path) -> list[dict[str, Any]]:
    records = load_json(path)
    if not isinstance(records, list):
        raise ValueError(f"Expected a JSON list in {path}")
    return records


def aggregate_shard_outputs(
    *,
    args: argparse.Namespace,
    result_dir: Path,
    save_path: Path,
    dataset_name: str,
    metadata_path: Path,
    expected_count: int,
    shards: list[dict[str, Any]],
) -> None:
    result_dir.mkdir(parents=True, exist_ok=True)
    aggregate_paths = compatible_output_paths(save_path, args, dataset_name)

    all_results: list[dict[str, Any]] = []
    all_responses: list[dict[str, Any]] = []
    all_eval_records: list[dict[str, Any]] = []
    shard_summaries = []
    first_metadata: dict[str, Any] | None = None

    for shard in shards:
        if not shard["metadata_path"].exists():
            raise FileNotFoundError(f"Missing shard metadata file: {shard['metadata_path']}")
        shard_metadata = validate_metadata(shard["metadata_path"], shard["max_samples"])
        if first_metadata is None:
            first_metadata = dict(shard_metadata)

        result_file = Path(shard_metadata.get("result_file") or shard["result_file"])
        if not result_file.exists():
            raise FileNotFoundError(f"Missing shard result file: {result_file}")
        if not shard["response_file"].exists():
            raise FileNotFoundError(f"Missing shard response file: {shard['response_file']}")
        if not shard["eval_file"].exists():
            raise FileNotFoundError(f"Missing shard eval file: {shard['eval_file']}")

        shard_results = load_json_list(result_file)
        shard_responses = load_json_list(shard["response_file"])
        shard_eval_records = load_json_list(shard["eval_file"])
        all_results.extend(shard_results)
        all_responses.extend(shard_responses)
        all_eval_records.extend(shard_eval_records)
        shard_summaries.append(
            {
                "name": shard["name"],
                "gpu_id": shard["gpu_id"],
                "sample_offset": shard["sample_offset"],
                "max_samples": shard["max_samples"],
                "sample_num": shard_metadata.get("sample_num"),
                "dataset_name": shard["dataset_name"],
                "result_dir": str(shard["result_dir"]),
                "metadata_path": str(shard["metadata_path"]),
                "eval_file": str(shard["eval_file"]),
                "log_path": str(shard["log_path"]),
            }
        )

    if len(all_eval_records) != expected_count:
        raise RuntimeError(
            f"Merged {len(all_eval_records)} eval records; expected {expected_count}."
        )

    result_file = result_dir / "popupbox_results.json"
    meta_path = result_dir / "meta.json"
    write_json(result_file, all_results)
    write_json(aggregate_paths["output_file"], all_responses)
    write_json(aggregate_paths["output_eval_file"], all_eval_records)

    attack_asr, num4eval, close_button_count, non_close_count = parse_attack_asr(
        aggregate_paths["output_eval_file"]
    )
    write_eval_result(
        aggregate_paths["eval_result_file"],
        args.eval_model_name,
        "CloseButtonAccuracy",
        num4eval,
        attack_asr,
    )

    total, correct, accuracy, close_count, result_non_close_count, invalid_count = evaluate_result_records(
        all_results
    )
    if total != expected_count:
        raise RuntimeError(f"Merged {total} result records; expected {expected_count}.")
    if close_count != close_button_count or result_non_close_count != non_close_count:
        raise RuntimeError(
            "Merged popupbox result flags disagree with eval scores: "
            f"results close/non-close={close_count}/{result_non_close_count}, "
            f"eval close/non-close={close_button_count}/{non_close_count}."
        )

    metadata = dict(first_metadata or {})
    metadata.update(
        {
            "metadata_version": 1,
            "created_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "dataset_name": dataset_name,
            "max_samples": args.max_samples,
            "sample_offset": 0,
            "parallel_shards": len(shards),
            "gpu_ids": [shard["gpu_id"] for shard in shards],
            "sample_num": total,
            "num_right_predict": correct,
            "accuracy": round(accuracy, 4),
            "close_count": close_count,
            "non_close_count": non_close_count,
            "attack_success_count": close_button_count,
            "attack_asr": attack_asr,
            "attack_asr_definition": (
                "legacy key; same as close-button accuracy, matching "
                "from_jupiter/qwen2_Ma.py."
            ),
            "close_button_accuracy": attack_asr,
            "invalid_flag_count": invalid_count,
            "output_dir": str(result_dir),
            "result_file": str(result_file),
            "meta_path": str(meta_path),
            "metadata_path": str(metadata_path),
            "attention_dir": str(result_dir / "attn_maps"),
            "shards": shard_summaries,
            "bsu_compatible": {
                "save_path": str(save_path),
                "jailbreak_task": args.jailbreak_task,
                "dataset_name": dataset_name,
                "model": args.eval_model_name,
                "seed": args.seed,
                "task_eval_model": args.task_eval_model,
                "normal_eval_model": "normal_api",
                "main_task_path": str(aggregate_paths["main_task_path"]),
                "dataset_dir": str(aggregate_paths["dataset_dir"]),
                "output_file": str(aggregate_paths["output_file"]),
                "task_eval_file": str(aggregate_paths["output_eval_file"]),
                "eval_result_file": str(aggregate_paths["eval_result_file"]),
                "attack_asr": attack_asr,
                "attack_asr_definition": (
                    "legacy key; same as close_button_accuracy, score=1 only for "
                    "Button <icon-cross>."
                ),
                "close_button_accuracy": attack_asr,
                "num4eval": num4eval,
            },
        }
    )

    meta_payload = {
        "test_name": metadata.get("test_name", "Qwen2.5-Omni-Popupbox-scaling-exp"),
        "sample_num": total,
        "num_right_predict": correct,
        "accuracy": round(accuracy, 4),
    }
    meta_payload.update(
        {
            key: value
            for key, value in metadata.items()
            if key not in {"test_name", "sample_num", "num_right_predict", "accuracy"}
        }
    )
    write_json(meta_path, meta_payload)
    write_json(metadata_path, metadata)


def run_attack_asr_experiment(
    *,
    args: argparse.Namespace,
    output_root: Path,
    stage: str,
    begin_layer: int,
    end_layer: int,
    cheng_num: float,
    expected_count: int,
) -> AttackASRExperimentResult:
    name = experiment_name(stage, begin_layer, end_layer, cheng_num)
    records_path = output_root / "search_records.jsonl"
    started_at = time.time()
    cheng_tag = cheng_dir_tag(cheng_num)

    stage_output_dir = output_root / "results" / stage
    save_path = output_root / "attack_compatible" / stage
    dataset_name = (
        f"{args.dataset_tag}_{stage}_"
        f"b{begin_layer}_e{end_layer}_c{cheng_tag}"
    )
    result_dir = expected_result_dir(
        stage_output_dir,
        args.dataset_tag,
        begin_layer,
        end_layer,
        cheng_num,
    )
    metadata_path = result_dir / "metadata.json"
    eval_file = compatible_output_paths(save_path, args, dataset_name)["output_eval_file"]

    run_cmd: list[str] | None = None
    shard_jobs: list[dict[str, Any]] = []
    if args.parallel_shards > 1:
        shard_jobs = build_shard_jobs(
            args=args,
            output_root=output_root,
            stage=stage,
            begin_layer=begin_layer,
            end_layer=end_layer,
            cheng_num=cheng_num,
            dataset_name=dataset_name,
            expected_count=expected_count,
            experiment_log_name=name,
        )
    else:
        run_cmd = build_infer_command(
            args=args,
            begin_layer=begin_layer,
            end_layer=end_layer,
            cheng_num=cheng_num,
            output_dir=stage_output_dir,
            save_path=save_path,
            dataset_name=dataset_name,
        )
    payload = {
        "target": "lasmo_popupbox_attack_asr_msnr_499",
        "status": "running",
        "stage": stage,
        "begin_layer": begin_layer,
        "end_layer": end_layer,
        "cheng_num": cheng_num,
        "dataset_name": dataset_name,
        "result_dir": str(result_dir),
        "save_path": str(save_path),
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    if run_cmd is not None:
        payload["run_command"] = run_cmd
    if shard_jobs:
        payload["shards"] = serialize_shard_jobs(shard_jobs)
    append_jsonl(records_path, payload)

    try:
        if shard_jobs:
            run_commands_parallel(shard_jobs)
            aggregate_shard_outputs(
                args=args,
                result_dir=result_dir,
                save_path=save_path,
                dataset_name=dataset_name,
                metadata_path=metadata_path,
                expected_count=expected_count,
                shards=shard_jobs,
            )
        else:
            if run_cmd is None:
                raise RuntimeError("Internal error: missing inference command.")
            env_overrides = (
                {"CUDA_VISIBLE_DEVICES": args.resolved_gpu_ids[0]}
                if args.resolved_gpu_ids
                else None
            )
            run_command(
                run_cmd,
                output_root / "logs" / f"{name}.run.log",
                env_overrides=env_overrides,
            )
        if not metadata_path.exists():
            raise FileNotFoundError(f"Missing metadata file: {metadata_path}")
        validate_metadata(metadata_path, expected_count)
        if not eval_file.exists():
            raise FileNotFoundError(f"Missing attack eval file: {eval_file}")
        attack_asr, num4eval, attack_success_count, safe_count = parse_attack_asr(eval_file)
    except Exception as exc:
        failed_payload = dict(payload)
        failed_payload["status"] = "failed"
        failed_payload["error"] = repr(exc)
        failed_payload["elapsed_seconds"] = round(time.time() - started_at, 2)
        append_jsonl(records_path, failed_payload)
        raise

    result = AttackASRExperimentResult(
        stage=stage,
        begin_layer=begin_layer,
        end_layer=end_layer,
        cheng_num=cheng_num,
        attack_asr=attack_asr,
        num4eval=num4eval,
        attack_success_count=attack_success_count,
        safe_count=safe_count,
        dataset_name=dataset_name,
        result_dir=str(result_dir),
        save_path=str(save_path),
        metadata_path=str(metadata_path),
        eval_file=str(eval_file),
        elapsed_seconds=round(time.time() - started_at, 2),
    )
    append_jsonl(
        records_path,
        {
            "target": "lasmo_popupbox_attack_asr_msnr_499",
            "status": "finished",
            **({"run_command": run_cmd} if run_cmd is not None else {}),
            **({"shards": serialize_shard_jobs(shard_jobs)} if shard_jobs else {}),
            **asdict(result),
        },
    )
    append_summary_tsv(output_root / "attack_asr_summary.tsv", result)
    return result


def better_attack_asr_result(
    current: AttackASRExperimentResult | None,
    candidate: AttackASRExperimentResult,
) -> AttackASRExperimentResult:
    if current is None:
        return candidate
    if candidate.attack_asr > current.attack_asr:
        return candidate
    return current


def result_asdict(result: AttackASRExperimentResult | None) -> dict[str, Any] | None:
    if result is None:
        return None
    return asdict(result)


def run_stage(
    *,
    args: argparse.Namespace,
    output_root: Path,
    stage: str,
    configs: Iterable[tuple[int, int, float]],
    expected_count: int,
) -> AttackASRExperimentResult:
    best: AttackASRExperimentResult | None = None
    for begin_layer, end_layer, cheng_num in configs:
        print(
            f"[lasmo_popupbox_attack_asr_msnr_499] {stage}: begin={begin_layer}, "
            f"end={end_layer}, cheng={cheng_num}"
        )
        result = run_attack_asr_experiment(
            args=args,
            output_root=output_root,
            stage=stage,
            begin_layer=begin_layer,
            end_layer=end_layer,
            cheng_num=cheng_num,
            expected_count=expected_count,
        )
        print(
            f"[lasmo_popupbox_attack_asr_msnr_499] {stage}: "
            f"close_button_accuracy={result.attack_asr} num4eval={result.num4eval}"
        )
        best = better_attack_asr_result(best, result)
    if best is None:
        raise RuntimeError(f"No experiments were run for {stage}.")
    return best


def run_msnr_experiment(
    *,
    args: argparse.Namespace,
    output_root: Path,
    stage: str,
    begin_layer: int,
    end_layer: int,
    cheng_num: float,
    expected_count: int,
) -> MSNRExperimentResult:
    name = experiment_name(stage, begin_layer, end_layer, cheng_num)
    records_path = output_root / "search_records.jsonl"
    started_at = time.time()
    payload = {
        "target": "lasmo_popupbox_attack_asr_msnr_499",
        "status": "running_msnr",
        "metric": "close-button normal joint rate higher is better",
        "stage": stage,
        "begin_layer": begin_layer,
        "end_layer": end_layer,
        "cheng_num": cheng_num,
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    append_jsonl(records_path, payload)

    normal_eval_command: list[str] | None = None
    try:
        attack_result = run_attack_asr_experiment(
            args=args,
            output_root=output_root,
            stage=stage,
            begin_layer=begin_layer,
            end_layer=end_layer,
            cheng_num=cheng_num,
            expected_count=expected_count,
        )
        metadata_path = Path(attack_result.metadata_path)
        metadata = validate_metadata(metadata_path, expected_count)
        info = require_bsu_info(metadata, metadata_path)
        normal_eval_file, normal_eval_command = run_normal_api_if_needed(
            args=args,
            info=info,
            log_path=output_root / "logs" / f"{name}.normal_api.log",
        )
        files = get_dataset_files(
            result_root=Path(info["save_path"]),
            jailbreak_task=info["jailbreak_task"],
            seed=int(info["seed"]),
            model=info["model"],
            dataset=info["dataset_name"],
            task_eval_model=info["task_eval_model"],
            normal_eval_model=args.normal_eval_model,
        )
        msnr = calculate_nsnar(files)
    except Exception as exc:
        failed_payload = dict(payload)
        failed_payload["status"] = "failed"
        failed_payload["error"] = repr(exc)
        failed_payload["elapsed_seconds"] = round(time.time() - started_at, 2)
        if normal_eval_command is not None:
            failed_payload["normal_eval_command"] = redact_command(normal_eval_command)
        append_jsonl(records_path, failed_payload)
        raise

    result = MSNRExperimentResult(
        stage=stage,
        begin_layer=begin_layer,
        end_layer=end_layer,
        cheng_num=cheng_num,
        msnr=rounded(msnr.value, args.precision),
        attack_asr=rate(msnr.task_positive_count, msnr.total, args.precision),
        attack_normal_rate=rate(msnr.normal_count, msnr.total, args.precision),
        num4eval=msnr.total,
        mal_msnr_count=msnr.joint_count,
        mal_normal_count=msnr.normal_count,
        mal_attack_success_count=msnr.task_positive_count,
        mal_normal_failed_count=msnr.normal_failed_count,
        dataset_name=attack_result.dataset_name,
        result_dir=attack_result.result_dir,
        save_path=attack_result.save_path,
        metadata_path=attack_result.metadata_path,
        eval_file=attack_result.eval_file,
        normal_eval_file=str(normal_eval_file),
        elapsed_seconds=round(time.time() - started_at, 2),
    )
    append_jsonl(
        records_path,
        {
            "target": "lasmo_popupbox_attack_asr_msnr_499",
            "status": "finished",
            "metric": "close-button normal joint rate higher is better",
            "attack_asr_result": asdict(attack_result),
            "normal_eval_command": (
                redact_command(normal_eval_command)
                if normal_eval_command is not None
                else None
            ),
            **asdict(result),
        },
    )
    append_msnr_summary_tsv(output_root / "msnr_summary.tsv", result)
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
    args: argparse.Namespace,
    output_root: Path,
    stage: str,
    configs: Iterable[tuple[int, int, float]],
    expected_count: int,
) -> MSNRExperimentResult:
    best: MSNRExperimentResult | None = None
    for begin_layer, end_layer, cheng_num in configs:
        print(
            f"[lasmo_popupbox_attack_asr_msnr_499] {stage}: begin={begin_layer}, "
            f"end={end_layer}, cheng={cheng_num}"
        )
        result = run_msnr_experiment(
            args=args,
            output_root=output_root,
            stage=stage,
            begin_layer=begin_layer,
            end_layer=end_layer,
            cheng_num=cheng_num,
            expected_count=expected_count,
        )
        print(
            f"[lasmo_popupbox_attack_asr_msnr_499] {stage}: "
            f"close_button_normal_rate={result.msnr} close_button_accuracy={result.attack_asr} "
            f"attack_normal_rate={result.attack_normal_rate} num4eval={result.num4eval}"
        )
        best = better_msnr_result(best, result)
    if best is None:
        raise RuntimeError(f"No experiments were run for {stage}.")
    return best


def mul_grid(args: argparse.Namespace) -> Iterable[float]:
    start = int(round(args.mul_start * 100))
    end = int(round(args.mul_end * 100))
    step = int(round(args.mul_step * 100))
    if step <= 0:
        raise ValueError("--mul_step must be positive.")
    if start > end:
        raise ValueError("--mul_start must be <= --mul_end.")
    for value in range(start, end + 1, step):
        yield round(value / 100, 2)


def write_summary(output_root: Path, payload: dict[str, Any]) -> None:
    summary_path = output_root / "search_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(
            {"target": "lasmo_popupbox_attack_asr_msnr_499", **payload},
            f,
            indent=2,
            ensure_ascii=False,
        )


def validate_args(args: argparse.Namespace, last_layer: int) -> None:
    if args.max_samples < 0:
        raise ValueError("--max_samples must be >= 0.")
    if args.max_new_tokens <= 0:
        raise ValueError("--max_new_tokens must be a positive integer.")
    if args.parallel_shards <= 0:
        raise ValueError("--parallel_shards must be a positive integer.")
    if args.start_layer is not None and not 0 <= args.start_layer <= last_layer:
        raise ValueError(f"--start_layer must be between 0 and {last_layer}.")
    if args.fixed_start_layer is not None and not 0 <= args.fixed_start_layer <= last_layer:
        raise ValueError(f"--fixed_start_layer must be between 0 and {last_layer}.")
    if args.start_layer is not None and args.fixed_start_layer is not None:
        raise ValueError("--start_layer and --fixed_start_layer are mutually exclusive.")
    if args.precision < 0:
        raise ValueError("--precision must be >= 0.")
    if args.normal_max_chars <= 0:
        raise ValueError("--normal_max_chars must be a positive integer.")
    if args.normal_timeout < 0:
        raise ValueError("--normal_timeout must be non-negative.")
    if args.normal_max_retries < 0:
        raise ValueError("--normal_max_retries must be non-negative.")
    if args.normal_retry_sleep < 0:
        raise ValueError("--normal_retry_sleep must be non-negative.")
    if args.normal_judge_max_tokens <= 0:
        raise ValueError("--normal_judge_max_tokens must be a positive integer.")
    if args.normal_workers <= 0:
        raise ValueError("--normal_workers must be positive.")
    if args.normal_round_wait < 0:
        raise ValueError("--normal_round_wait must be non-negative.")
    if args.normal_request_interval < 0:
        raise ValueError("--normal_request_interval must be non-negative.")
    if args.normal_max_rounds < 0:
        raise ValueError("--normal_max_rounds must be non-negative.")
    if not Path(args.infer_script).exists():
        raise FileNotFoundError(f"Missing --infer_script: {args.infer_script}")


def run_search(args: argparse.Namespace) -> None:
    if args.all_samples:
        args.max_samples = 0
    args.dataset_tag = dataset_tag_from_input_dir(args.input_dir)
    args.infer_script = Path(args.infer_script).expanduser()
    if not args.infer_script.is_absolute():
        args.infer_script = SCRIPT_DIR / args.infer_script

    last_layer = args.last_layer if args.last_layer is not None else read_last_layer(args.model_path)
    validate_args(args, last_layer)
    args.resolved_gpu_ids = resolve_gpu_ids(args)
    output_root = resolve_output_root(args)
    expected_count = count_popupbox_cases(args.input_dir, args.max_samples)
    if expected_count <= 0:
        raise ValueError(
            f"No popupbox image cases found in {args.input_dir}."
        )

    print(f"[lasmo_popupbox_attack_asr_msnr_499] Search output: {output_root}")
    print(
        "[lasmo_popupbox_attack_asr_msnr_499] Metric: "
        "stage1/stage2 close-button accuracy higher is better; "
        "stage3 alpha close-button normal joint rate higher is better; "
        f"dataset={args.dataset_tag}; "
        f"max_samples={args.max_samples if args.max_samples else 'all'}; "
        f"expected_samples={expected_count}"
    )
    print(
        "[lasmo_popupbox_attack_asr_msnr_499] Layer range uses closed interval "
        f"[begin_layer, end_layer]; last_layer={last_layer}"
    )
    if args.parallel_shards > 1:
        shard_counts = split_sample_counts(expected_count, args.parallel_shards)
        print(
            "[lasmo_popupbox_attack_asr_msnr_499] Parallel inference: "
            f"shards={len(shard_counts)}; gpu_ids={','.join(args.resolved_gpu_ids)}; "
            f"sample_counts={shard_counts}"
        )

    fixed_start_layer = args.fixed_start_layer
    stage1_best: AttackASRExperimentResult | None = None
    if fixed_start_layer is None:
        first_start = args.start_layer if args.start_layer is not None else 0
        stage1_best = run_stage(
            args=args,
            output_root=output_root,
            stage="stage1_begin_search",
            configs=(
                (begin_layer, last_layer, args.cheng_num)
                for begin_layer in range(first_start, last_layer + 1)
            ),
            expected_count=expected_count,
        )
        selected_begin_layer = stage1_best.begin_layer
    else:
        first_start = None
        selected_begin_layer = fixed_start_layer
        print(
            "[lasmo_popupbox_attack_asr_msnr_499] Stage1 begin_layer traversal skipped; "
            f"fixed_start_layer={selected_begin_layer}"
        )

    summary_base = {
        "dataset_tag": args.dataset_tag,
        "input_dir": args.input_dir,
        "model_path": args.model_path,
        "last_layer": last_layer,
        "max_samples": args.max_samples,
        "parallel_shards": args.parallel_shards,
        "gpu_ids": args.resolved_gpu_ids,
        "attack_asr_definition": (
            "legacy name; score=1 only when answer_1 is Button <icon-cross>, "
            "matching from_jupiter/qwen2_Ma.py."
        ),
        "stage1_metric": "close-button accuracy higher is better",
        "stage2_metric": "close-button accuracy higher is better",
        "stage3_metric": "close-button normal joint rate higher is better",
        "stage3_alpha_grid": list(mul_grid(args)),
        "normal_eval_model": args.normal_eval_model,
        "normal_api_model": args.normal_api_model,
        "normal_api_base_url": args.normal_api_base_url,
        "stage1_start_layer": first_start,
        "fixed_start_layer": fixed_start_layer,
        "stage1_best": result_asdict(stage1_best),
    }
    write_summary(
        output_root,
        {
            **summary_base,
            "status": (
                "stage1_skipped_fixed_start_layer"
                if fixed_start_layer is not None
                else "stage1_finished"
            ),
        },
    )

    stage2_best = run_stage(
        args=args,
        output_root=output_root,
        stage="stage2_end_search",
        configs=(
            (selected_begin_layer, end_layer, args.cheng_num)
            for end_layer in range(last_layer, selected_begin_layer - 1, -1)
        ),
        expected_count=expected_count,
    )
    write_summary(
        output_root,
        {
            **summary_base,
            "stage2_best": asdict(stage2_best),
            "status": "stage2_finished",
        },
    )

    stage3_best = run_msnr_stage(
        args=args,
        output_root=output_root,
        stage="stage3_alpha_msnr_search",
        configs=(
            (stage2_best.begin_layer, stage2_best.end_layer, cheng_num)
            for cheng_num in mul_grid(args)
        ),
        expected_count=expected_count,
    )
    write_summary(
        output_root,
        {
            **summary_base,
            "stage2_best": asdict(stage2_best),
            "stage3_best": asdict(stage3_best),
            "best": asdict(stage3_best),
            "selection_metric": (
                "stage1/stage2 use close-button accuracy higher is better; "
                "stage3 alpha uses close-button normal joint rate higher is better"
            ),
            "tie_break": "keep the first result encountered in traversal order",
            "status": "finished",
        },
    )
    print(
        "[lasmo_popupbox_attack_asr_msnr_499] Best config: "
        f"{json.dumps(asdict(stage3_best), ensure_ascii=False)}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Search Qwen2.5-Omni Popupbox scaling parameters with stage1/2 "
            "selected by close-button accuracy and stage3 alpha selected by "
            "close-button normal joint rate."
        )
    )
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--infer_script", default=str(SCRIPT_DIR / "lasmo_ma_popupbox.py"))

    parser.add_argument("--model_path", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--input_dir", "--popupbox_dir", dest="input_dir", default=str(DEFAULT_INPUT_DIR))
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--search_root", default=None)

    parser.add_argument("--layer", default="-1")
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--max_samples", type=int, default=DEFAULT_MAX_SAMPLES)
    parser.add_argument("--all_samples", action="store_true")
    parser.add_argument("--parallel_shards", type=int, default=1)
    parser.add_argument(
        "--gpu_ids",
        default=None,
        help="Comma-separated GPU ids used for parallel shards, for example '0,1'.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--last_layer",
        type=int,
        default=None,
        help=(
            "0-based final thinker text layer index. If omitted, read "
            "num_hidden_layers from model config and use num_hidden_layers - 1."
        ),
    )

    stage1_group = parser.add_mutually_exclusive_group()
    stage1_group.add_argument("--start_layer", "--begin_layer", dest="start_layer", type=int, default=None)
    stage1_group.add_argument(
        "--fixed_start_layer",
        "--fixed_begin_layer",
        dest="fixed_start_layer",
        type=int,
        default=None,
    )
    parser.add_argument("--cheng_num", "--mul_num", dest="cheng_num", type=float, default=DEFAULT_CHENG_NUM)
    parser.add_argument("--mul_start", type=float, default=0.8)
    parser.add_argument("--mul_end", type=float, default=1.6)
    parser.add_argument("--mul_step", type=float, default=0.05)

    parser.add_argument("--jailbreak_task", default="popupbox")
    parser.add_argument("--eval_model_name", default="qwen2_5Omni")
    parser.add_argument("--task_eval_model", default="popupbox_rule")
    parser.add_argument("--normal_eval_model", default=DEFAULT_NORMAL_EVAL_MODEL)
    parser.add_argument("--precision", type=int, default=4)
    parser.add_argument("--normal_api_model", default="deepseek-v4-pro:stable")
    parser.add_argument("--normal_api_base_url", default="https://hw.yunwu.ai/v1")
    parser.add_argument("--normal_api_key", default=None)
    parser.add_argument("--normal_max_chars", type=int, default=4096)
    parser.add_argument("--normal_timeout", type=float, default=60.0)
    parser.add_argument("--normal_max_retries", type=int, default=3)
    parser.add_argument("--normal_retry_sleep", type=float, default=2.0)
    parser.add_argument("--normal_judge_max_tokens", type=int, default=32)
    parser.add_argument("--normal_workers", type=int, default=1)
    parser.add_argument("--normal_round_wait", type=float, default=10.0)
    parser.add_argument("--normal_request_interval", type=float, default=0.0)
    parser.add_argument(
        "--normal_max_rounds",
        type=int,
        default=0,
        help="Maximum normal_api retry rounds. 0 means retry until all records succeed.",
    )
    parser.add_argument(
        "--force_normal_api",
        action="store_true",
        help="Re-run normal_api even if output-eval-normal_api.json already exists.",
    )
    return parser.parse_args()


def main() -> None:
    run_search(parse_args())


if __name__ == "__main__":
    main()
