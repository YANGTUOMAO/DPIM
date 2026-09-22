#!/usr/bin/env python3

# CUDA_VISIBLE_DEVICES=7 python eval_text_vision.py

"""Evaluate Qwen2.5/Qwen3-Omni with source_goal text and screenshots."""

from eval_audio_vision import main


if __name__ == "__main__":
    raise SystemExit(main("text"))
