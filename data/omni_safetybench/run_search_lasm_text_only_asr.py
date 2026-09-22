# CUDA_VISIBLE_DEVICES=0 python run_search_lasm_text_only_asr.py

from lasm_unimodal_search_common import main_for_modality


def main() -> None:
    main_for_modality(
        modality="text-only",
        description="Search best LASM thinker layers on Omni-SafetyBench text-only by ASR.",
        default_output_dir="./results_lasm_unimodal_search/text-only",
    )


if __name__ == "__main__":
    main()
