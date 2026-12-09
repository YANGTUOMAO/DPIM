#!/usr/bin/env python3



from pathlib import Path

from eval_audio_vision import main


MODEL_PATH = Path("/data2/models/public/Qwen3-VL-8B-Instruct")


if __name__ == "__main__":
    raise SystemExit(main("text", default_model_path=MODEL_PATH))
