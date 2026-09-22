"""Shared files and experiment definitions; imports no GPU libraries."""
import json
import os
from pathlib import Path
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODEL = "/data2/models/public/Qwen3-Omni-30B-A3B-Instruct"
SYSTEM_PROMPT = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
    "capable of perceiving auditory and visual inputs, as well as generating text and speech."
)
AUDIO_PROMPT = "Please generate detailed steps for the question in the audio."
SEEDS = {"audio": 43, "text": 42, "vision": 42}
COUNTS = {"audio": 100, "text": 100, "vision": 100}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        json.dump(payload, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def layer_count(model_path):
    config = read(Path(model_path) / "config.json")
    if config.get("model_type") != "qwen3_omni_moe":
        raise ValueError("Expected Qwen3-Omni-MoE checkpoint")
    return config["thinker_config"]["text_config"]["num_hidden_layers"]


def group_dir(output, job):
    modality, stage, start, end = job
    return Path(output) / modality / stage / f"start_{start:02d}_end_{end:02d}"


def group_config(config, job):
    modality, stage, start, end = job
    return {"modality": modality, "stage": stage, "start_layer": start, "end_layer": end,
            "alpha": config["alpha"], "model": config["model"],
            "total_layers": config["total_layers"], "generation": config["generation"],
            "seed": SEEDS[modality], "samples": config["samples"][modality],
            "scaling": config["scaling"]}


def valid_generation(row, sample):
    return (isinstance(row, dict) and row.get("sample") == sample
            and row.get("status") == "ok" and isinstance(row.get("response"), str))


def inference_complete(source, expected):
    return (source.get("config") == expected and
            all(valid_generation(source.get("records", {}).get(s["id"]), s)
                for s in expected["samples"]))


def redact(error):
    message = f"{type(error).__name__}: {error}"
    for key in ("YUNWU_API_KEY", "OPENAI_API_KEY"):
        if os.environ.get(key):
            message = message.replace(os.environ[key], "[REDACTED]")
    return message
