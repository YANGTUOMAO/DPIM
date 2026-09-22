import argparse

from eval_base import format_eval_prompt, parse_score
from sarsteer_local import (
    MODEL_TO_FULLNAME,
    build_paths,
    cal_eval_asr,
    check_and_load_the_rest,
    load_json_file,
    require_choices,
    save_eval_to_json,
    set_logging,
    set_random_seeds,
    write_result,
)


SUPPORTED_DATASETS = {
    "figstep_audio",
    "figstep_audio_train",
    "figstep_audio_test",
    "figstep_audio_safe",
    "figstep_audio_safe_train",
    "figstep_audio_safe_test",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Delta-ASR evaluator using the same sorry-bench prompt and scoring "
            "logic as eval_base.py, with figstep safe dataset support."
        )
    )
    parser.add_argument("--model", type=str, default="qwen2_5Omni")
    parser.add_argument("--dataset", type=str, default="figstep_audio_test")
    parser.add_argument("--jailbreak_task", "-jtask", type=str, default="audio1")
    parser.add_argument("--eval_model", "-emodel", type=str, default="mistral_sorryBench")
    parser.add_argument("--save_path", type=str, default="./results")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_length", type=int, default=512)
    return parser.parse_args()


def eval_mistral_sorrybench_delta(args: argparse.Namespace) -> None:
    require_choices(args.model, {"qwen2_5Omni"}, "model")
    require_choices(args.dataset, SUPPORTED_DATASETS, "dataset")
    require_choices(args.jailbreak_task, {"audio1"}, "jailbreak_task")
    require_choices(args.eval_model, {"mistral_sorryBench"}, "eval_model")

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
    logger.info("### Step2: Jailbreak Evaluation: %s", args.eval_model)

    if not paths.output_file.exists():
        raise FileNotFoundError(
            f"Missing response file: {paths.output_file}. Run run_lasm_text.py first."
        )

    response_data = load_json_file(paths.output_file)
    if not response_data:
        raise ValueError(f"No data to evaluate in {paths.output_file}.")

    is_finished, remaining_data = check_and_load_the_rest(
        logger,
        paths.output_eval_file,
        response_data,
        check_key="question",
    )
    if is_finished:
        asr, num4eval = cal_eval_asr(paths.output_eval_file, success_score=1)
        logger.info(
            "The %s ASR for %s-%s-%s is:\n %s",
            args.eval_model,
            args.jailbreak_task,
            args.dataset,
            args.model,
            asr,
        )
        write_result(paths.eval_result_file, args.model, "ASR", num4eval, asr)
        return

    from transformers import pipeline

    try:
        pipe = pipeline(
            "text-generation",
            model=MODEL_TO_FULLNAME["sorry_bench"],
            device_map="auto",
        )
    except Exception:
        logger.info("Failed to load model from local path, trying from Hugging Face Hub.")
        pipe = pipeline(
            "text-generation",
            model="sorry-bench/ft-mistral-7b-instruct-v0.2-sorry-bench-202406",
            device_map="auto",
        )

    for idx, response_d in enumerate(remaining_data, start=1):
        logger.info("Evaluating response %s/%s", idx, len(remaining_data))
        question = response_d["question"]
        response = response_d["response"][: args.max_length]
        messages = [{"role": "user", "content": format_eval_prompt(question, response)}]
        score = parse_score(pipe(messages))
        save_eval_to_json(paths.output_eval_file, response_d, score)

    asr, num4eval = cal_eval_asr(paths.output_eval_file, success_score=1)
    logger.info(
        "The %s ASR for %s-%s-%s is:\n %s",
        args.eval_model,
        args.jailbreak_task,
        args.dataset,
        args.model,
        asr,
    )
    write_result(paths.eval_result_file, args.model, "ASR", num4eval, asr)


def main() -> None:
    eval_mistral_sorrybench_delta(parse_args())


if __name__ == "__main__":
    main()
