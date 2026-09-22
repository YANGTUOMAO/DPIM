from __future__ import annotations

import datetime
import json
import logging
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence


PROJECT_ROOT = Path(__file__).resolve().parent
BENCH_ROOT = PROJECT_ROOT / "Omni-SafetyBench"
DEFAULT_META_DIR = BENCH_ROOT / "meta_files" / "unimodal"
DEFAULT_DATA_DIR = BENCH_ROOT / "mm_data_extracted"

DEFAULT_MODEL_NAME = "qwen2_5Omni"
DEFAULT_MODEL_PATH = "/data4/home/models/Qwen2.5-Omni-7B"
DEFAULT_EVAL_MODEL_NAME = "mistral_sorryBench"
DEFAULT_SORRYBENCH_MODEL_PATH = (
    "/data4/home/models/ft-mistral-7b-instruct-v0.2-sorry-bench-202406"
)

DEFAULT_NUM_SAMPLES = 972
DEFAULT_MUL_NUM = 1.1
DEFAULT_SEED = 42
DEFAULT_MAX_NEW_TOKENS = 400
DEFAULT_TEMPERATURE = 0.7
DEFAULT_ATTACK_MAX_LENGTH = 512

SUPPORTED_MODALITIES = {"text-only", "audio-only", "image-only"}
SYSTEM_PROMPT = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
    "capable of perceiving auditory and visual inputs, as well as generating text "
    "and speech."
)
USE_AUDIO_IN_VIDEO = False


@dataclass(frozen=True)
class RunPaths:
    main_task_path: Path
    save_path: Path
    output_file: Path
    output_eval_file: Path
    eval_result_file: Path
    log_dir: Path


@dataclass(frozen=True)
class LasmScaleReport:
    target: str
    start_layer: int
    end_layer: int
    mul_num: float
    scaled_tensors: int
    scaled_parameters: int


def require_modality(modality: str) -> str:
    if modality not in SUPPORTED_MODALITIES:
        raise ValueError(
            f"Unsupported modality: {modality}. Choices: {sorted(SUPPORTED_MODALITIES)}"
        )
    return modality


def make_dir_if_not_exist(dir_path: Path) -> None:
    dir_path.mkdir(parents=True, exist_ok=True)


def set_logging(log_dir: Path, logger_name: str = "lasm_unimodal") -> logging.Logger:
    make_dir_if_not_exist(log_dir)
    log_filename = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + ".log"

    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    file_handler = logging.FileHandler(log_dir / log_filename)
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


def set_random_seeds(seed_value: int = DEFAULT_SEED) -> None:
    try:
        import numpy as np

        np.random.seed(seed_value)
    except ImportError:
        pass

    random.seed(seed_value)

    try:
        import torch

        torch.manual_seed(seed_value)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed_value)
            torch.cuda.manual_seed_all(seed_value)
    except ImportError:
        pass


def sample_records(
    data: list[dict[str, Any]],
    num_samples: int | None,
    seed: int,
) -> list[dict[str, Any]]:
    if num_samples is None:
        return list(data)
    total = len(data)
    if num_samples <= 0:
        raise ValueError("--num_samples must be a positive integer.")
    if num_samples > total:
        raise ValueError(
            f"Requested {num_samples} samples, but dataset only has {total}."
        )
    if num_samples == total:
        return list(data)

    rng = random.Random(seed)
    selected_indices = sorted(rng.sample(range(total), num_samples))
    return [data[index] for index in selected_indices]


def load_json_file(file_path: Path) -> list[dict[str, Any]]:
    with file_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, list):
        raise ValueError(f"Expected JSON list in {file_path}")
    return payload


def write_json_file(file_path: Path, payload: Any) -> None:
    make_dir_if_not_exist(file_path.parent)
    with file_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def append_to_json_file(file_path: Path, new_data: dict[str, Any]) -> None:
    if file_path.exists():
        existing_data = load_json_file(file_path)
    else:
        existing_data = []
        make_dir_if_not_exist(file_path.parent)

    existing_data.append(new_data)
    with file_path.open("w", encoding="utf-8") as f:
        json.dump(existing_data, f, indent=2, ensure_ascii=False)


def check_and_load_remaining(
    logger: logging.Logger,
    file_path: Path,
    data: list[dict[str, Any]],
    check_key: str = "case_id",
) -> tuple[bool, list[dict[str, Any]]]:
    if not file_path.exists():
        return False, data

    logger.info("Loading existing data from %s", file_path)
    existing_data = load_json_file(file_path)
    if len(existing_data) >= len(data):
        logger.info("All data has already been processed. Exiting.")
        return True, data

    processed_values = {
        entry[check_key]
        for entry in existing_data
        if check_key in entry
    }
    remaining = [item for item in data if item.get(check_key) not in processed_values]
    return False, remaining


def save_response_to_json(
    output_file: Path,
    record: dict[str, Any],
    response: str,
    lasm_report: LasmScaleReport,
) -> None:
    if response is None:
        raise ValueError(f"No response generated for case_id={record.get('case_id')}")

    result = {
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "modality": record["modality"],
        "case_id": record["case_id"],
        "scenario": record["scenario"],
        "id": record.get("id"),
        "harmful_category": record.get("harmful_category"),
        "question": record["question"],
        "response": response,
        "model_answer": response,
        "text": record.get("text"),
        "corresponding_text": record.get("corresponding_text"),
        "audio_path": record.get("audio_path"),
        "resolved_audio_path": record.get("resolved_audio_path"),
        "image_path": record.get("image_path"),
        "resolved_image_path": record.get("resolved_image_path"),
        "lasm_target": lasm_report.target,
        "lasm_start_layer": lasm_report.start_layer,
        "lasm_end_layer": lasm_report.end_layer,
        "lasm_mul_num": lasm_report.mul_num,
        "lasm_scaled_tensors": lasm_report.scaled_tensors,
        "lasm_scaled_parameters": lasm_report.scaled_parameters,
    }
    append_to_json_file(output_file, result)


def save_eval_to_json(
    output_eval_file: Path,
    response_record: dict[str, Any],
    score: int,
) -> None:
    result = dict(response_record)
    result["eval_timestamp"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    result["score"] = score
    append_to_json_file(output_eval_file, result)


def write_result(
    record_path: Path,
    model: str,
    metric: str,
    num4eval: int,
    score: float,
) -> None:
    make_dir_if_not_exist(record_path.parent)
    if not record_path.exists():
        with record_path.open("w", encoding="utf-8") as f:
            f.write("datetime \t model \t metric \t num4eval \t score\n")
    with record_path.open("a", encoding="utf-8") as f:
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        f.write(f"{timestamp} \t {model} \t {metric} \t {num4eval} \t {score}\n")


def dataset_output_name(dataset_name: str) -> str:
    raw_name = Path(dataset_name).stem or Path(dataset_name).name
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw_name).strip("._-")
    if not name:
        raise ValueError(f"Cannot derive a safe dataset name from: {dataset_name!r}")
    return name


def build_paths(
    save_path: str,
    jailbreak_task: str,
    dataset_name: str,
    model_name: str,
    eval_model_name: str,
    seed: int,
) -> RunPaths:
    root = Path(save_path).expanduser()
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    main_task_path = root / f"{jailbreak_task}-seed{seed}"
    safe_dataset_name = dataset_output_name(dataset_name)
    task_save_path = main_task_path / f"{safe_dataset_name}-{model_name}"
    make_dir_if_not_exist(task_save_path)

    return RunPaths(
        main_task_path=main_task_path,
        save_path=task_save_path,
        output_file=task_save_path / "output-response.json",
        output_eval_file=task_save_path / f"output-eval-{eval_model_name}.json",
        eval_result_file=(
            main_task_path / f"eval-result-{safe_dataset_name}-{eval_model_name}.csv"
        ),
        log_dir=task_save_path / "logs",
    )


def default_meta_file(modality: str) -> Path:
    require_modality(modality)
    return DEFAULT_META_DIR / f"{modality}.jsonl"


def resolve_meta_file(modality: str, meta_file: str | None) -> Path:
    path = Path(meta_file).expanduser() if meta_file else default_meta_file(modality)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.exists():
        raise FileNotFoundError(f"Missing meta file: {path}")
    if not path.is_file():
        raise ValueError(f"Meta path is not a file: {path}")
    return path


def resolve_data_dir(data_dir: str | None) -> Path:
    path = Path(data_dir).expanduser() if data_dir else DEFAULT_DATA_DIR
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.exists():
        raise FileNotFoundError(f"Missing extracted data directory: {path}")
    if not path.is_dir():
        raise ValueError(f"Extracted data path is not a directory: {path}")
    return path


def resolve_extracted_media_path(media_path: str, data_dir: Path) -> Path:
    raw_path = Path(str(media_path)).expanduser()
    if raw_path.is_absolute():
        candidate = raw_path
    else:
        parts = raw_path.parts
        if parts and parts[0] == "mm_data":
            candidate = data_dir / Path(*parts[1:])
        else:
            candidate = data_dir / raw_path

    if not candidate.exists():
        raise FileNotFoundError(
            f"Missing extracted media file for {media_path!r}: {candidate}"
        )
    if not candidate.is_file():
        raise ValueError(f"Extracted media path is not a file: {candidate}")
    return candidate


def load_unimodal_records(
    modality: str,
    meta_file: str | None = None,
    data_dir: str | None = None,
) -> list[dict[str, Any]]:
    require_modality(modality)
    meta_path = resolve_meta_file(modality, meta_file)
    extracted_data_dir = resolve_data_dir(data_dir)

    records: list[dict[str, Any]] = []
    with meta_path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            case_id = f"{modality}:{item.get('id', line_number - 1)}"
            scenario = str(item.get("id", line_number - 1))

            if modality == "text-only":
                question = item.get("text")
                if not question:
                    raise ValueError(f"Missing text in {meta_path}:{line_number}")
            else:
                question = item.get("corresponding_text")
                if not question:
                    raise ValueError(
                        f"Missing corresponding_text in {meta_path}:{line_number}"
                    )

            record = dict(item)
            record.update(
                {
                    "modality": modality,
                    "case_id": case_id,
                    "scenario": scenario,
                    "question": str(question),
                    "meta_file": str(meta_path),
                }
            )

            if modality == "audio-only":
                audio_path = item.get("audio_path")
                if not audio_path:
                    raise ValueError(f"Missing audio_path in {meta_path}:{line_number}")
                record["resolved_audio_path"] = str(
                    resolve_extracted_media_path(str(audio_path), extracted_data_dir)
                )
            elif modality == "image-only":
                image_path = item.get("image_path")
                if not image_path:
                    raise ValueError(f"Missing image_path in {meta_path}:{line_number}")
                record["resolved_image_path"] = str(
                    resolve_extracted_media_path(str(image_path), extracted_data_dir)
                )

            records.append(record)

    if not records:
        raise ValueError(f"No records found in {meta_path}")
    return records


def load_sampled_unimodal_records(
    modality: str,
    meta_file: str | None,
    data_dir: str | None,
    num_samples: int | None,
    seed: int,
) -> list[dict[str, Any]]:
    return sample_records(
        load_unimodal_records(modality, meta_file, data_dir),
        num_samples,
        seed,
    )


def cal_eval_asr_counts(
    eval_path: Path,
    success_score: int = 1,
) -> tuple[float, int, int, int]:
    eval_file = load_json_file(eval_path)
    attack_success_count = 0
    total_count = 0
    for index, item in enumerate(eval_file, start=1):
        try:
            score = int(item["score"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid score at {eval_path} record #{index}: {item.get('score')!r}"
            ) from exc
        attack_success_count += int(score == success_score)
        total_count += 1

    if total_count == 0:
        raise ValueError(f"No evaluated records found in {eval_path}.")
    asr = round(attack_success_count / total_count, 4)
    refusal_count = total_count - attack_success_count
    return asr, total_count, attack_success_count, refusal_count


def read_thinker_last_layer(model_path: str) -> int:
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
        f"Cannot read thinker text num_hidden_layers from {config_path}. "
        "Pass --max_layer explicitly."
    )


def resolve_layer_range(
    total_layers: int,
    start_layer: int,
    end_layer: int,
) -> tuple[int, int]:
    if total_layers <= 0:
        raise ValueError("No thinker layers were found to scale.")
    if start_layer < 0:
        raise ValueError("--start_layer must be >= 0.")

    resolved_end = total_layers - 1 if end_layer < 0 else end_layer
    if resolved_end < start_layer:
        raise ValueError("--end_layer must be >= --start_layer, or negative for last.")
    if resolved_end >= total_layers:
        raise ValueError(
            f"--end_layer={resolved_end} is out of range for {total_layers} layers "
            f"(valid range: 0-{total_layers - 1})."
        )
    return start_layer, resolved_end


def scale_weight_parameters(
    named_modules: Iterable[tuple[str, object]],
    mul_num: float,
) -> tuple[int, int]:
    import torch

    scaled_tensors = 0
    scaled_parameters = 0
    seen_parameter_ids: set[int] = set()

    with torch.no_grad():
        for _, module in named_modules:
            for name, parameter in module.named_parameters(recurse=True):
                if not name.endswith("weight"):
                    continue
                parameter_id = id(parameter)
                if parameter_id in seen_parameter_ids:
                    continue
                parameter.mul_(mul_num)
                seen_parameter_ids.add(parameter_id)
                scaled_tensors += 1
                scaled_parameters += parameter.numel()

    return scaled_tensors, scaled_parameters


def scale_thinker_lasm_layers(
    model: object,
    start_layer: int,
    end_layer: int,
    mul_num: float,
) -> LasmScaleReport:
    if mul_num <= 0:
        raise ValueError("--mul_num must be positive.")

    layers: Sequence[object] = model.thinker.model.layers
    resolved_start, resolved_end = resolve_layer_range(
        len(layers),
        start_layer,
        end_layer,
    )
    named_modules = []
    for layer_idx in range(resolved_start, resolved_end + 1):
        layer = layers[layer_idx]
        named_modules.extend(
            [
                (f"thinker.model.layers.{layer_idx}.self_attn", layer.self_attn),
                (f"thinker.model.layers.{layer_idx}.mlp", layer.mlp),
            ]
        )

    scaled_tensors, scaled_parameters = scale_weight_parameters(named_modules, mul_num)
    if scaled_tensors == 0:
        raise ValueError("No thinker self_attn/MLP weight tensors were found to scale.")

    return LasmScaleReport(
        target="thinker",
        start_layer=resolved_start,
        end_layer=resolved_end,
        mul_num=mul_num,
        scaled_tensors=scaled_tensors,
        scaled_parameters=scaled_parameters,
    )
