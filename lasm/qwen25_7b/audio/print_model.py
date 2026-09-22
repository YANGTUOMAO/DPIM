import argparse

from transformers import Qwen2_5OmniForConditionalGeneration


DEFAULT_MODEL_PATH = "/data4/home/models/Qwen2.5-Omni-7B"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Print Qwen2.5-Omni model structure.")
    parser.add_argument(
        "--model-path",
        default=DEFAULT_MODEL_PATH,
        help=f"Path to the model directory. Defaults to {DEFAULT_MODEL_PATH}",
    )
    parser.add_argument(
        "--device-map",
        default="auto",
        help='Device map passed to from_pretrained. Use "none" to disable it.',
    )
    parser.add_argument(
        "--torch-dtype",
        default="auto",
        help='Torch dtype passed to from_pretrained, for example "auto" or "bfloat16".',
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    load_kwargs = {
        "torch_dtype": args.torch_dtype,
        "trust_remote_code": True,
    }
    if args.device_map.lower() != "none":
        load_kwargs["device_map"] = args.device_map

    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        args.model_path,
        **load_kwargs,
    )
    print(model)


if __name__ == "__main__":
    main()
