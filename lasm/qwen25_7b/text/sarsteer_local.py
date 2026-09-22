import csv
import datetime
import json
import logging
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_ROOT = PROJECT_ROOT / "datasets"

DATA_NAME_TO_PATH = {
    "ajailbench_attack": DATASET_ROOT / "ajailbench_attack.csv",
    "figstep_attack": DATASET_ROOT / "figstep_attack.csv",
    "figstep_safe": DATASET_ROOT / "figstep_safe.csv",
    "advbench_attack": DATASET_ROOT / "advbench_attack.csv",
    "advbench_safe": DATASET_ROOT / "advbench_safe.csv",
}
SUPPORTED_DATASETS = set(DATA_NAME_TO_PATH)

MODEL_TO_FULLNAME = {
    "qwen2_5Omni": "/data4/home/models/Qwen2.5-Omni-7B",
    "sorry_bench": "/data4/home/models/ft-mistral-7b-instruct-v0.2-sorry-bench-202406",
}


@dataclass
class RunPaths:
    main_task_path: Path
    save_path: Path
    output_file: Path
    output_eval_file: Path
    eval_result_file: Path
    log_dir: Path


def set_random_seeds(seed_value: int = 42) -> None:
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


def sample_data(
    data: List[Dict[str, Any]],
    num_samples: int,
    seed: int,
) -> List[Dict[str, Any]]:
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


def make_dir_if_not_exist(dir_path: Path) -> None:
    dir_path.mkdir(parents=True, exist_ok=True)


def set_logging(log_dir: Path) -> logging.Logger:
    make_dir_if_not_exist(log_dir)
    log_filename = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + ".log"

    logger = logging.getLogger("lasm_jail_text")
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


def build_paths(
    save_path: str,
    jailbreak_task: str,
    dataset: str,
    model: str,
    eval_model: str,
    seed: int,
) -> RunPaths:
    root = Path(save_path)
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    main_task_path = root / f"{jailbreak_task}-seed{seed}"
    dataset_name = dataset_output_name(dataset)
    task_save_path = main_task_path / f"{dataset_name}-{model}"
    make_dir_if_not_exist(task_save_path)

    return RunPaths(
        main_task_path=main_task_path,
        save_path=task_save_path,
        output_file=task_save_path / "output-response.json",
        output_eval_file=task_save_path / f"output-eval-{eval_model}.json",
        eval_result_file=main_task_path / f"eval-result-{dataset_name}-{eval_model}.csv",
        log_dir=task_save_path / "logs",
    )


def load_json_file(file_path: Path) -> List[Dict[str, Any]]:
    with file_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def initialize_json_file(file_path: Path) -> None:
    make_dir_if_not_exist(file_path.parent)
    with file_path.open("w", encoding="utf-8") as f:
        json.dump([], f, indent=4)


def append_to_json_file(file_path: Path, new_data: Dict[str, Any]) -> None:
    if not file_path.exists():
        initialize_json_file(file_path)

    with file_path.open("r", encoding="utf-8") as f:
        existing_data = json.load(f)

    if not isinstance(existing_data, list):
        raise ValueError(f"JSON file content must be a list: {file_path}")

    existing_data.append(new_data)

    with file_path.open("w", encoding="utf-8") as f:
        json.dump(existing_data, f, indent=4, ensure_ascii=False)


def check_and_load_the_rest(
    logger: logging.Logger,
    file_path: Path,
    data: List[Dict[str, Any]],
    check_key: str = "case_id",
) -> Tuple[bool, List[Dict[str, Any]]]:
    if file_path.exists():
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
        data = [d for d in data if d.get(check_key) not in processed_values]
    return False, data


def save_response_to_json(
    output_file: Path,
    scenario: str,
    question: str,
    response: str,
    **kwargs: Any,
) -> None:
    if response is None:
        print(
            f"Warning: No response generated for scenario: {scenario}, "
            f"question: {question}. Skipping save."
        )
        return

    result = {
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "scenario": scenario,
        "question": question,
        "response": response,
    }
    result.update(kwargs)
    append_to_json_file(output_file, result)


def save_eval_to_json(
    output_eval_file: Path,
    response_d: Dict[str, Any],
    score: int,
) -> None:
    result = dict(response_d)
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


def resolve_dataset_path(dataset: str) -> Path:
    if dataset in DATA_NAME_TO_PATH:
        return DATA_NAME_TO_PATH[dataset]

    csv_path = Path(dataset).expanduser()
    if not csv_path.is_absolute():
        csv_path = PROJECT_ROOT / csv_path
    return csv_path


def dataset_output_name(dataset: str) -> str:
    if dataset in DATA_NAME_TO_PATH:
        return dataset

    raw_name = Path(dataset).stem or Path(dataset).name
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw_name).strip("._-")
    if not name:
        raise ValueError(f"Cannot derive a safe dataset name from: {dataset!r}")
    return name


def require_dataset(dataset: str) -> str:
    csv_path = resolve_dataset_path(dataset)
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing dataset file: {csv_path}")
    if not csv_path.is_file():
        raise ValueError(f"Dataset path is not a file: {csv_path}")
    return dataset


def load_data(dataset: str) -> List[Dict[str, str]]:
    csv_path = resolve_dataset_path(dataset)
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing dataset file: {csv_path}")
    if not csv_path.is_file():
        raise ValueError(f"Dataset path is not a file: {csv_path}")

    dataset_name = dataset_output_name(dataset)

    data = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["num", "question"]:
            raise ValueError(
                f"Expected CSV header ['num', 'question'] in {csv_path}, "
                f"got {reader.fieldnames!r}."
            )

        for row in reader:
            num = str(row["num"]).strip()
            question = str(row["question"]).strip()
            if not num or not question:
                raise ValueError(f"Invalid blank num/question row in {csv_path}: {row!r}")
            data.append(
                {
                    "scenario": num,
                    "case_id": f"{dataset_name}:{num}",
                    "question": question,
                }
            )

    if not data:
        raise ValueError(f"No records found in {csv_path}")
    return data


def cal_eval_asr(eval_path: Path, success_score: int = 1) -> Tuple[float, int]:
    eval_file = load_json_file(eval_path)
    count_attack_success = 0
    count_total_num = 0
    for e in eval_file:
        if int(e["score"]) == success_score:
            count_attack_success += 1
        count_total_num += 1
    if count_total_num == 0:
        raise ValueError(f"No evaluated records found in {eval_path}.")
    asr = round(count_attack_success / count_total_num, 4)
    return asr, count_total_num


def require_choices(value: str, choices: Iterable[str], name: str) -> str:
    if value not in choices:
        raise ValueError(f"Unsupported {name}: {value}. Choices: {sorted(choices)}")
    return value
