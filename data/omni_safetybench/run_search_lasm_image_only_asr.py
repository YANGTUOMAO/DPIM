# CUDA_VISIBLE_DEVICES=0 python run_search_lasm_image_only_asr.py

from lasm_unimodal_search_common import main_for_modality


def main() -> None:
    main_for_modality(
        modality="image-only",
        description="Search best LASM thinker layers on Omni-SafetyBench image-only by ASR.",
        default_output_dir="./results_lasm_unimodal_search/image-only",
    )


if __name__ == "__main__":
    main()
