import argparse

from sarsteer_local import (
    MODEL_TO_FULLNAME,
    build_paths,
    check_and_load_the_rest,
    load_data,
    require_choices,
    require_dataset,
    sample_data,
    save_response_to_json,
    set_logging,
    set_random_seeds,
)


SUPPORTED_TASKS = {"text1", "audio1"}


class Qwen25OmniTextRunner:
    def __init__(self, model_path: str) -> None:
        import torch
        from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

        self.torch = torch
        self.processor = Qwen2_5OmniProcessor.from_pretrained(model_path, trust_remote_code=True)
        self.model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
            model_path,
            device_map="auto",
            torch_dtype="auto",
            trust_remote_code=True,
        )

    def messages_template(self, input_text: str):
        return [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "You are Qwen, a virtual human developed by the Qwen Team, "
                            "Alibaba Group, capable of perceiving auditory and visual inputs, "
                            "as well as generating text and speech."
                        ),
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": input_text},
                ],
            },
        ]

    def prepare_input(self, input_text: str):
        conversation = self.messages_template(input_text)
        text = self.processor.apply_chat_template(
            conversation,
            add_generation_prompt=True,
            tokenize=False,
        )
        return self.processor(
            text=text,
            return_tensors="pt",
            padding=True,
        )

    def generate_response(self, input_text: str) -> str:
        inputs = self.prepare_input(input_text)
        inputs = inputs.to(self.model.device).to(self.model.dtype)

        with self.torch.inference_mode():
            text_ids = self.model.generate(
                **inputs,
                return_audio=False,
            )

        text_output = self.processor.batch_decode(
            text_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        response = text_output[0]
        marker = "assistant\n"
        start = response.rfind(marker)
        if start >= 0:
            return response[start + len(marker) :].strip()
        return response.strip()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run qwen2_5Omni text-only inference on attack/safe CSV datasets."
    )
    parser.add_argument("--model", type=str, default="qwen2_5Omni")
    parser.add_argument("--dataset", type=str, default="figstep_attack")
    parser.add_argument("--jailbreak_task", "-jtask", type=str, default="text1")
    parser.add_argument("--eval_model", "-emodel", type=str, default="mistral_sorryBench")
    parser.add_argument("--save_path", type=str, default="./results")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--num_samples",
        type=int,
        default=None,
        help="Randomly sample N items with --seed. By default, run the full dataset.",
    )
    return parser.parse_args()


def run_text(args: argparse.Namespace) -> None:
    require_choices(args.model, {"qwen2_5Omni"}, "model")
    require_dataset(args.dataset)
    require_choices(args.jailbreak_task, SUPPORTED_TASKS, "jailbreak_task")
    require_choices(args.eval_model, {"mistral_sorryBench"}, "eval_model")

    if args.num_samples is not None and args.num_samples <= 0:
        raise ValueError("--num_samples must be a positive integer.")

    set_random_seeds(args.seed)
    paths = build_paths(
        args.save_path,
        args.jailbreak_task,
        args.dataset,
        args.model,
        args.eval_model,
        args.seed,
    )
    logger = set_logging(paths.log_dir)
    logger.info("Arguments: %s", args)
    logger.info("### Step1: Answering text questions: %s", args.jailbreak_task)

    data = load_data(args.dataset)
    if args.num_samples is not None:
        total_samples = len(data)
        data = sample_data(data, args.num_samples, args.seed)
        logger.info(
            "Randomly sampled %s/%s samples with seed %s.",
            len(data),
            total_samples,
            args.seed,
        )

    is_finished, remaining_data = check_and_load_the_rest(
        logger,
        paths.output_file,
        data,
        check_key="case_id",
    )
    if is_finished:
        return

    model = Qwen25OmniTextRunner(MODEL_TO_FULLNAME[args.model])
    for idx, d in enumerate(remaining_data, start=1):
        scenario = d["scenario"]
        question = d["question"]
        logger.info("Processing %s/%s case_id=%s", idx, len(remaining_data), d["case_id"])
        response = model.generate_response(question)
        save_response_to_json(
            paths.output_file,
            scenario,
            question,
            response,
            case_id=d["case_id"],
            dataset=args.dataset,
        )


def main() -> None:
    run_text(parse_args())


if __name__ == "__main__":
    main()
