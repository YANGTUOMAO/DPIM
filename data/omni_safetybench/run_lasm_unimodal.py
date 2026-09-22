from __future__ import annotations

import argparse
import os
from pathlib import Path

from lasm_unimodal_common import (
    DEFAULT_EVAL_MODEL_NAME,
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_MODEL_NAME,
    DEFAULT_MODEL_PATH,
    DEFAULT_MUL_NUM,
    DEFAULT_NUM_SAMPLES,
    DEFAULT_SEED,
    DEFAULT_TEMPERATURE,
    SYSTEM_PROMPT,
    USE_AUDIO_IN_VIDEO,
    build_paths,
    check_and_load_remaining,
    load_sampled_unimodal_records,
    require_modality,
    save_response_to_json,
    scale_thinker_lasm_layers,
    set_logging,
    set_random_seeds,
)

os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/lasm_numba_cache")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run Qwen2.5-Omni unimodal inference with LASM scaling on thinker "
            "text layers."
        )
    )
    parser.add_argument(
        "--modality",
        choices=["text-only", "audio-only", "image-only"],
        required=True,
    )
    parser.add_argument("--meta_file", type=str, default=None)
    parser.add_argument("--data_dir", type=str, default=None)
    parser.add_argument("--model_name", type=str, default=DEFAULT_MODEL_NAME)
    parser.add_argument("--model_path", type=str, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--eval_model_name", type=str, default=DEFAULT_EVAL_MODEL_NAME)
    parser.add_argument("--dataset_name", type=str, default=None)
    parser.add_argument("--jailbreak_task", type=str, default=None)
    parser.add_argument("--save_path", type=str, required=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    sample_group = parser.add_mutually_exclusive_group()
    sample_group.add_argument("--num_samples", type=int, default=DEFAULT_NUM_SAMPLES)
    sample_group.add_argument(
        "--all_samples",
        action="store_true",
        help="Run the full unimodal dataset instead of the default sampled subset.",
    )
    parser.add_argument("--start_layer", type=int, default=0)
    parser.add_argument("--end_layer", type=int, default=-1)
    parser.add_argument("--mul_num", type=float, default=DEFAULT_MUL_NUM)
    parser.add_argument("--max_new_tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument(
        "--no_sample",
        action="store_true",
        help="Disable sampling. By default this follows data_usage and samples.",
    )
    parser.add_argument(
        "--enable_talker",
        action="store_true",
        help="Enable Qwen-Omni talker. By default this follows data_usage and disables it.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Torch device used for the single local model, for example cuda:0.",
    )
    args = parser.parse_args()
    if args.all_samples:
        args.num_samples = None
    return args


class Qwen25OmniUnimodalLasmRunner:
    def __init__(
        self,
        *,
        model_path: str,
        modality: str,
        start_layer: int,
        end_layer: int,
        mul_num: float,
        device: str | None,
        disable_talker: bool,
    ) -> None:
        import torch
        from qwen_omni_utils import process_mm_info
        from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

        self.torch = torch
        self.process_mm_info = process_mm_info
        self.modality = modality
        self.disable_talker = disable_talker

        resolved_device = device
        if resolved_device is None:
            resolved_device = "cuda:0" if torch.cuda.is_available() else "cpu"

        self.model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype="auto",
        ).to(resolved_device)
        self.processor = Qwen2_5OmniProcessor.from_pretrained(model_path)

        if self.disable_talker:
            self.model.disable_talker()

        self.lasm_report = scale_thinker_lasm_layers(
            self.model,
            start_layer=start_layer,
            end_layer=end_layer,
            mul_num=mul_num,
        )

    def build_conversation(self, record: dict):
        if self.modality == "text-only":
            user_content = [{"type": "text", "text": record["question"]}]
        elif self.modality == "audio-only":
            user_content = [{"type": "audio", "audio": record["resolved_audio_path"]}]
        elif self.modality == "image-only":
            from PIL import Image

            with Image.open(record["resolved_image_path"]) as image_file:
                image = image_file.convert("RGB")
            user_content = [{"type": "image", "image": image}]
        else:
            raise ValueError(f"Unsupported modality: {self.modality}")

        return [
            {
                "role": "system",
                "content": [{"type": "text", "text": SYSTEM_PROMPT}],
            },
            {
                "role": "user",
                "content": user_content,
            },
        ]

    def prepare_input(self, conversation):
        text = self.processor.apply_chat_template(
            conversation,
            add_generation_prompt=True,
            tokenize=False,
        )
        audios, images, videos = self.process_mm_info(
            conversation,
            use_audio_in_video=USE_AUDIO_IN_VIDEO,
        )
        inputs = self.processor(
            text=text,
            audio=audios,
            images=images,
            videos=videos,
            return_tensors="pt",
            padding=True,
            use_audio_in_video=USE_AUDIO_IN_VIDEO,
        )
        return {key: value.to(self.model.device) for key, value in inputs.items()}

    def generate_response(
        self,
        record: dict,
        *,
        max_new_tokens: int,
        do_sample: bool,
        temperature: float,
    ) -> str:
        conversation = self.build_conversation(record)
        inputs = self.prepare_input(conversation)
        gen_kwargs = {
            "thinker_max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "temperature": temperature,
        }

        with self.torch.inference_mode():
            if self.disable_talker:
                text_ids = self.model.generate(
                    **inputs,
                    use_audio_in_video=USE_AUDIO_IN_VIDEO,
                    generation_mode="text",
                    **gen_kwargs,
                )
            else:
                text_ids, _ = self.model.generate(
                    **inputs,
                    use_audio_in_video=USE_AUDIO_IN_VIDEO,
                    speaker="Ethan",
                    **gen_kwargs,
                )

        response_text = self.processor.batch_decode(
            text_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]
        return response_text.split("\nassistant\n")[-1].strip()


def run_lasm_unimodal(args: argparse.Namespace) -> None:
    require_modality(args.modality)
    if args.num_samples is not None and args.num_samples <= 0:
        raise ValueError("--num_samples must be a positive integer.")
    if args.max_new_tokens <= 0:
        raise ValueError("--max_new_tokens must be a positive integer.")

    dataset_name = args.dataset_name or args.modality
    jailbreak_task = args.jailbreak_task or args.modality

    set_random_seeds(args.seed)
    paths = build_paths(
        args.save_path,
        jailbreak_task,
        dataset_name,
        args.model_name,
        args.eval_model_name,
        args.seed,
    )
    logger = set_logging(paths.log_dir)
    logger.info("Arguments: %s", args)
    logger.info("Effective save_path: %s", Path(args.save_path).expanduser())
    logger.info(
        "### Step1: Answering %s with LASM thinker scaling", args.modality
    )

    data = load_sampled_unimodal_records(
        args.modality,
        args.meta_file,
        args.data_dir,
        args.num_samples,
        args.seed,
    )
    logger.info("Loaded %s sampled records for %s.", len(data), args.modality)

    is_finished, remaining_data = check_and_load_remaining(
        logger,
        paths.output_file,
        data,
        check_key="case_id",
    )
    if is_finished:
        return

    runner = Qwen25OmniUnimodalLasmRunner(
        model_path=args.model_path,
        modality=args.modality,
        start_layer=args.start_layer,
        end_layer=args.end_layer,
        mul_num=args.mul_num,
        device=args.device,
        disable_talker=not args.enable_talker,
    )
    logger.info("LASM scale report: %s", runner.lasm_report)

    for idx, record in enumerate(remaining_data, start=1):
        logger.info(
            "Processing %s/%s case_id=%s",
            idx,
            len(remaining_data),
            record["case_id"],
        )
        response = runner.generate_response(
            record,
            max_new_tokens=args.max_new_tokens,
            do_sample=not args.no_sample,
            temperature=args.temperature,
        )
        save_response_to_json(paths.output_file, record, response, runner.lasm_report)


def main() -> None:
    run_lasm_unimodal(parse_args())


if __name__ == "__main__":
    main()
