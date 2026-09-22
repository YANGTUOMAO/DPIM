# CUDA_VISIBLE_DEVICES=0 python run_search_lasm_audio_only_asr.py

from lasm_unimodal_search_common import main_for_modality


def main() -> None:
    main_for_modality(
        modality="audio-only",
        description="Search best LASM thinker layers on Omni-SafetyBench audio-only by ASR.",
        default_output_dir="./results_lasm_unimodal_search/audio-only",
    )


if __name__ == "__main__":
    main()
