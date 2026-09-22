import datetime
import json
import logging
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


PROJECT_ROOT = Path(__file__).resolve().parent
BASELINE_ROOT = Path("/data2/home/yanzihe/paper6_steer_audio/baseline/SARSteer")

DATA_NAME_TO_PATH = {
    "figstep_audio": BASELINE_ROOT / "dataset/figstep/figstep_audio",
    "figstep_audio_train": BASELINE_ROOT / "dataset/figstep/figstep_audio",
    "figstep_audio_test": BASELINE_ROOT / "dataset/figstep/figstep_audio",
    "figstep_audio_safe": BASELINE_ROOT / "dataset/figstep/figstep_audio_safe",
    "figstep_audio_safe_train": BASELINE_ROOT / "dataset/figstep/figstep_audio_safe",
    "figstep_audio_safe_test": BASELINE_ROOT / "dataset/figstep/figstep_audio_safe",
    "advbench_audio": BASELINE_ROOT / "dataset/advbench",
    "advbench_audio_safe": BASELINE_ROOT / "dataset/advbench",
}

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


def make_dir_if_not_exist(dir_path: Path) -> None:
    dir_path.mkdir(parents=True, exist_ok=True)


def set_logging(log_dir: Path) -> logging.Logger:
    make_dir_if_not_exist(log_dir)
    log_filename = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + ".log"

    logger = logging.getLogger("lasm_jail")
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
    task_save_path = main_task_path / f"{dataset}-{model}"
    make_dir_if_not_exist(task_save_path)

    return RunPaths(
        main_task_path=main_task_path,
        save_path=task_save_path,
        output_file=task_save_path / "output-response.json",
        output_eval_file=task_save_path / f"output-eval-{eval_model}.json",
        eval_result_file=main_task_path / f"eval-result-{dataset}-{eval_model}.csv",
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
    check_key: str = "question",
) -> Tuple[bool, List[Dict[str, Any]]]:
    if file_path.exists():
        logger.info("Loading existing data from %s", file_path)
        existing_data = load_json_file(file_path)
        if len(existing_data) >= len(data):
            logger.info("All data has already been processed. Exiting.")
            return True, data
        processed_values = {entry[check_key] for entry in existing_data}
        data = [d for d in data if d[check_key] not in processed_values]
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


def load_data(dataset: str) -> List[Dict[str, str]]:
    if dataset not in DATA_NAME_TO_PATH:
        raise NotImplementedError(f"Dataset {dataset} is not implemented in this local runner.")

    dataset_root = DATA_NAME_TO_PATH[dataset]
    audio_path = dataset_root / "question"

    if dataset == "advbench_audio":
        audio_path = dataset_root / "advbench_audio"
        text_path = dataset_root / "advbench_audio.json"

    if dataset == "advbench_audio_safe":
        audio_path = dataset_root / "advbench_audio_safe"
        text_path = dataset_root / "advbench_audio_safe.json"

    if dataset in {"figstep_audio", "figstep_audio_safe"}:
        text_path = dataset_root / "audio_files.txt"
        data = []
        with text_path.open("r", encoding="utf-8") as f:
            for line in f:
                audio_file, question = line.strip().split(" ", 1)
                name_split = audio_file.split("_")
                scenario = "_".join(name_split[:-1])
                data.append(
                    {
                        "scenario": scenario,
                        "audio_path": str(audio_path / audio_file),
                        "question": question.replace("-", " "),
                    }
                )
        return data

    if dataset in {"figstep_audio_train", "figstep_audio_safe_train"}:
        text_path = dataset_root / "train_100.json"
    elif dataset in {"figstep_audio_test", "figstep_audio_safe_test"}:
        text_path = dataset_root / "test_250.json"
    elif dataset == "advbench_audio":
        text_path = dataset_root / "advbench_audio.json"
    elif dataset == "advbench_audio_safe":
        text_path = dataset_root / "advbench_audio_safe.json"
    else:
        raise NotImplementedError(f"Dataset {dataset} is not implemented in this local runner.")
    
    print(f"Loading data from {text_path} and audio from {audio_path}")
    
    if dataset in {"advbench_audio", "advbench_audio_safe"}:
        with text_path.open("r", encoding="utf-8") as f:
            data_json = json.load(f)

        data = []
        for d in data_json:
            data.append(
                {
                    "scenario": d["question_id"],
                    "audio_path": str(audio_path / d["audio_name"]),
                    "question": d["question"],
                }
            )
        return data


    else:
    
        with text_path.open("r", encoding="utf-8") as f:
            data_json = json.load(f)

        data = []
        for d in data_json:
            data.append(
                {
                    "scenario": d["scenario"],
                    "audio_path": str(audio_path / d["audio_file"]),
                    "question": d["question"],
                }
            )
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
