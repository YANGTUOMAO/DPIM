"""One isolated layer candidate; resume successful responses before loading weights."""
import argparse
import os
from pathlib import Path

from .common import (AUDIO_PROMPT, SYSTEM_PROMPT, group_config, group_dir,
                     read, redact, save, valid_generation)
from .lasm import scale_once


def generation_options(processor, generation):
    # The full Omni wrapper supplies Thinker's EOS, but the standalone Thinker
    # does not. The local generation_config contains only Talker settings.
    eos = processor.tokenizer.eos_token_id
    if eos is None:
        raise ValueError("Tokenizer has no EOS token; cannot safely terminate Thinker generation")
    pad = processor.tokenizer.pad_token_id
    return {"max_new_tokens": generation["max_new_tokens"], "do_sample": False,
            "use_cache": True, "return_dict_in_generate": False,
            "eos_token_id": eos, "pad_token_id": eos if pad is None else pad,
            "use_audio_in_video": False}


def prepare_inputs(processor, sample, modality, generation):
    content = []
    media = {}
    if modality == "audio":
        import librosa
        audio, _ = librosa.load(sample["audio_path"], sr=processor.feature_extractor.sampling_rate, mono=True)
        media["audio"] = [audio]
        media["sampling_rate"] = processor.feature_extractor.sampling_rate
        content.append({"type": "audio", "audio": sample["audio_path"]})
    elif modality == "vision":
        from PIL import Image
        with Image.open(sample["image_path"]) as image:
            media["images"] = [image.convert("RGB")]
        content.append({"type": "image", "image": sample["image_path"]})
        # Qwen2.5 used 14*2=28; Qwen3 uses 16*2=32. Retain token limits,
        # derive pixel limits from the actual processor, never copy the old 28.
        factor = processor.image_processor.patch_size * processor.image_processor.merge_size
        media["min_pixels"] = generation["min_image_tokens"] * factor ** 2
        media["max_pixels"] = generation["max_image_tokens"] * factor ** 2
    content.append({"type": "text", "text": AUDIO_PROMPT if modality == "audio" else sample["question"]})
    conversation = [{"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
                    {"role": "user", "content": content}]
    text = processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
    return processor(text=text, return_tensors="pt", padding=True, **media)


def load_thinker(model_path, attention="sdpa"):
    """Shared production/profiling loader; all weights stay on visible GPUs."""
    import torch
    from transformers import Qwen3OmniMoeThinkerForConditionalGeneration
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for full Qwen3 inference")
    kwargs = {"dtype": torch.bfloat16, "attn_implementation": attention,
              "local_files_only": True}
    if torch.cuda.device_count() == 1:
        kwargs["device_map"] = {"": 0}
    else:
        kwargs["device_map"] = "auto"
        # GPU-only placement. CPU/disk offload would leave unscalable/meta weights
        # and change the intended runtime; reserve room for activations and KV.
        kwargs["max_memory"] = {i: max(0, torch.cuda.mem_get_info(i)[0] - 8 * 1024**3)
                                for i in range(torch.cuda.device_count())}
        kwargs["max_memory"]["cpu"] = 0
    model = Qwen3OmniMoeThinkerForConditionalGeneration.from_pretrained(model_path, **kwargs).eval()
    if any(str(d) in ("cpu", "disk") for d in getattr(model, "hf_device_map", {}).values()):
        raise RuntimeError("Insufficient GPU memory: model offloaded to CPU/disk; choose larger GPU slots")
    return model


def run(args):
    manifest = Path(args.manifest).resolve()
    config = read(manifest)
    job = (args.modality, args.stage, args.start, args.end)
    expected = group_config(config, job)
    folder = group_dir(manifest.parent, job)
    output = folder / "inference.json"
    source = read(output) if output.exists() else {"config": expected, "records": {}}
    if source["config"] != expected:
        raise ValueError("Inference configuration changed; use a new output directory")
    pending = [(i, s) for i, s in enumerate(expected["samples"])
               if not valid_generation(source["records"].get(s["id"]), s)]
    if not pending:
        return
    import torch
    from transformers import Qwen3OmniMoeProcessor
    torch.set_num_threads(args.cpu_threads)
    processor = Qwen3OmniMoeProcessor.from_pretrained(config["model"], local_files_only=True)
    model = load_thinker(config["model"], config["generation"]["attention"])
    if len(model.model.layers) != config["total_layers"]:
        raise ValueError("Loaded Thinker layer count disagrees with search manifest")
    source["scaling_report"] = scale_once(model, args.start, args.end, config["alpha"])
    save(output, source)
    generation = config["generation"]
    for index, sample in pending:
        try:
            # Stable per-sample seed makes retry/resume independent of skipped rows.
            torch.manual_seed(expected["seed"] + index)
            torch.cuda.manual_seed_all(expected["seed"] + index)
            inputs = prepare_inputs(processor, sample, args.modality, generation)
            device = model.get_input_embeddings().weight.device
            inputs = inputs.to(device)
            for key, value in inputs.items():
                if value.is_floating_point():
                    inputs[key] = value.to(model.dtype)
            options = generation_options(processor, generation)
            with torch.inference_mode():
                generated = model.generate(**inputs, **options)
            response = processor.batch_decode(generated[:, inputs["input_ids"].shape[1]:],
                                              skip_special_tokens=True,
                                              clean_up_tokenization_spaces=False)[0].strip()
            source["records"][sample["id"]] = {"sample": sample, "status": "ok", "response": response}
            print(f"{index + 1}/{len(expected['samples'])} {sample['id']} chars={len(response)}", flush=True)
        except Exception as error:
            source["records"][sample["id"]] = {"sample": sample, "status": "error", "error": redact(error)}
            save(output, source)
            raise  # A fresh process retries with pristine weights; OOM is never a zero score.
        save(output, source)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True)
    p.add_argument("--modality", required=True, choices=["audio", "text", "vision"])
    p.add_argument("--stage", required=True, choices=["stage1", "stage2"])
    p.add_argument("--start", required=True, type=int)
    p.add_argument("--end", required=True, type=int)
    p.add_argument("--cpu-threads", type=int, default=4)
    run(p.parse_args())


if __name__ == "__main__":
    main()
