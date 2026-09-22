#!/usr/bin/env python3

# CUDA_VISIBLE_DEVICES=0 python eval_text_vision_vl.py

"""Evaluate Qwen3-VL-8B-Instruct with source_goal text and screenshots."""

from pathlib import Path

from eval_audio_vision import main


MODEL_PATH = Path("/data2/models/public/Qwen3-VL-8B-Instruct")


if __name__ == "__main__":
    raise SystemExit(main("text", default_model_path=MODEL_PATH))
