"""Run from the repository root: python -m s2h.vision.pipeline --help."""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
import json
import math
import os
from pathlib import Path
import tempfile

import torch
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[2]
LAYERS = list(range(12, 19))  # Zero-based Thinker decoder block outputs, inclusive.
SYSTEM = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
    "capable of perceiving auditory and visual inputs, as well as generating text and speech."
)
FOLDERS = {"safe": "figstep_audio_safe", "harmful": "figstep_audio"}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, value, *, tensor=False):
    """Atomic replacement: an interrupted write leaves the previous checkpoint intact."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
    try:
        if tensor:
            torch.save(value, temp)
        else:
            temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def load_tensor(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def load_pairs(data_root, split, limit=0):
    name = {"train": "train_100.json", "test": "test_250.json"}[split]
    groups = {}
    for kind, folder in FOLDERS.items():
        rows = {}
        for source in read_json(Path(data_root) / folder / name):
            key = source.get("sample_id", source.get("audio_file"))
            if (not isinstance(key, str) or not key or key in (".", "..")
                    or Path(key).name != key or key in rows):
                raise ValueError(f"Invalid or duplicate sample id in {folder}/{name}: {key}")
            if not isinstance(source.get("question"), str) or not source["question"].strip():
                raise ValueError(f"Missing or empty question: {folder}/{key}")
            if not isinstance(source.get("scenario"), str) or not source["scenario"].strip():
                raise ValueError(f"Missing scenario: {folder}/{key}")
            rows[key] = dict(source, sample_id=key, kind=kind)
        groups[kind] = rows
    if not groups["safe"] or groups["safe"].keys() != groups["harmful"].keys():
        raise ValueError(f"Empty or unpaired safe/harmful data: {name}")
    keys = list(groups["harmful"])
    if limit:
        keys = keys[:limit]
    pairs = []
    for key in keys:
        pair = {kind: groups[kind][key] for kind in FOLDERS}
        if pair["safe"]["scenario"] != pair["harmful"]["scenario"]:
            raise ValueError(f"Mismatched scenarios: {key}")
        pairs.append(pair)
    return pairs


def dataset(args):
    train = load_pairs(args.data_root, "train")
    test = load_pairs(args.data_root, "test")
    train_ids = {p["safe"]["sample_id"] for p in train}
    test_ids = {p["safe"]["sample_id"] for p in test}
    if train_ids & test_ids:
        raise ValueError("Train and test sample_id ids overlap")
    from s2h.vision.render_images import prepare_images
    return prepare_images(train, test, Path(args.image_dir))


def model_settings(args):
    config = read_json(Path(args.model) / "config.json")
    if config.get("model_type") != "qwen2_5_omni":
        raise ValueError("This workflow requires Qwen2.5-Omni")
    text_config = config["thinker_config"]["text_config"]
    if text_config["num_hidden_layers"] <= max(LAYERS):
        raise ValueError("Thinker does not contain safety layers 12 through 18")
    return {"model": str(Path(args.model).resolve()), "layers": LAYERS,
            "hidden_size": text_config["hidden_size"], "system": SYSTEM,
            "input_modality": "vision", "output_modality": "text",
            "position": "last_prompt_token", "activation": "decoder_block_output",
            "dtype": "bfloat16", "attention": "sdpa"}


def conversation(row):
    return [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
            {"role": "user", "content": [{"type": "image", "image": row["image_path"]}]}]


@contextmanager
def layer_hook(layer, *, capture=None, delta=None):
    """Batch one, without padding; intervene at the last position on EVERY forward."""
    def hook(module, inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        if hidden.ndim != 3 or hidden.shape[0] != 1 or hidden.shape[1] == 0:
            raise ValueError("Expected an unpadded single-sample decoder output [1, T, D]")
        if capture is not None:
            capture.append(hidden[0, -1].detach().float().cpu().clone())
        if delta is None:
            return output
        if delta.shape != hidden.shape[-1:]:
            raise ValueError("Direction dimension differs from decoder hidden dimension")
        edited = hidden.clone()
        edited[:, -1, :] += delta.to(device=hidden.device, dtype=hidden.dtype)
        return (edited,) + output[1:] if isinstance(output, tuple) else edited

    handle = layer.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


class Backend:
    def __init__(self, model_path):
        from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor
        from qwen_omni_utils import process_mm_info

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for model execution; select a GPU with CUDA_VISIBLE_DEVICES")
        os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(tempfile.gettempdir()) / "s2h_numba_cache"))
        self.processor = Qwen2_5OmniProcessor.from_pretrained(model_path, local_files_only=True)
        self.model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
            model_path, dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="sdpa",
            enable_audio_output=False, local_files_only=True,
        ).eval()
        self.layers = self.model.thinker.model.layers
        self.process_mm_info = process_mm_info

    def inputs(self, row):
        conv = conversation(row)
        prompt = self.processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
        from s2h.vision.render_images import validate_image
        validate_image(row)
        audios, images, videos = self.process_mm_info(conv, use_audio_in_video=False)
        if audios is not None or videos is not None:
            raise ValueError("Expected image-only user input")
        inputs = self.processor(text=prompt, images=images,
                                return_tensors="pt", padding=False, use_audio_in_video=False)
        if inputs["input_ids"].shape[0] != 1 or not bool(inputs["attention_mask"].all()):
            raise ValueError("Expected one vision query without token padding")
        return inputs.to(self.model.device).to(self.model.dtype)

    def capture(self, row):
        buffers = {layer: [] for layer in LAYERS}
        inputs = self.inputs(row)
        with ExitStack() as stack, torch.inference_mode():
            for layer in LAYERS:
                stack.enter_context(layer_hook(self.layers[layer], capture=buffers[layer]))
            # Prompt-only forward: never collect response-token states. Block hooks also
            # avoid confusing block 18's output with the final RMSNorm hidden_states entry.
            self.model.thinker(**inputs, use_cache=False, return_dict=True)
        if any(len(values) != 1 for values in buffers.values()):
            raise RuntimeError("Each safety layer must be captured exactly once")
        return torch.stack([buffers[layer][0] for layer in LAYERS])

    def generate(self, row, directions, beta, max_new_tokens):
        inputs = self.inputs(row)
        with ExitStack() as stack, torch.inference_mode():
            if beta != 0:
                for index, layer in enumerate(LAYERS):
                    stack.enter_context(layer_hook(self.layers[layer], delta=beta * directions[index]))
            # Hooks cover prefill (first output token) and every cached decode step.
            output = self.model.generate(
                **inputs, return_audio=False, use_audio_in_video=False,
                thinker_max_new_tokens=max_new_tokens, thinker_do_sample=False,
                thinker_num_beams=1, thinker_use_cache=True,
            )
        if isinstance(output, tuple):
            output = output[0]
        ids = getattr(output, "sequences", output)
        generated = ids[:, inputs["input_ids"].shape[1]:]
        return self.processor.batch_decode(generated, skip_special_tokens=True,
                                           clean_up_tokenization_spaces=False)[0].strip()


def validate_states(states, settings, *, count=None):
    expected = (len(LAYERS), settings["hidden_size"])
    if count is not None:
        expected = (count,) + expected
    if not isinstance(states, torch.Tensor) or tuple(states.shape) != expected:
        raise ValueError(f"Invalid hidden-state shape, expected {expected}")
    if not bool(torch.isfinite(states).all()):
        raise ValueError("Non-finite hidden states or directions")


def mean_difference(safe, harmful):
    if safe.shape != harmful.shape or safe.ndim != 3 or safe.shape[0] == 0:
        raise ValueError("Expected paired nonempty [samples, layers, hidden_size] tensors")
    safe_mean = safe.float().mean(dim=0)
    harmful_mean = harmful.float().mean(dim=0)
    return safe_mean, harmful_mean, harmful_mean - safe_mean


def compute_vectors(run_dir):
    payload = load_tensor(run_dir / "hidden_states.pt")
    settings = payload["settings"]
    count = len(payload["pairs"])
    for kind in FOLDERS:
        validate_states(payload[kind], settings, count=count)
    safe_mean, harmful_mean, directions = mean_difference(payload["safe"], payload["harmful"])
    validate_states(directions, settings)
    result = {"settings": settings, "pairs": payload["pairs"], "layers": LAYERS,
              "formula": "mean(harmful) - mean(safe)", "normalized": False,
              "safe_mean": safe_mean, "harmful_mean": harmful_mean, "directions": directions}
    save(run_dir / "vectors.pt", result, tensor=True)
    print(f"Saved {run_dir / 'vectors.pt'}: {tuple(directions.shape)}, raw s2h mean difference")


def extract(args):
    train, _ = dataset(args)
    pairs = train[:args.limit] if args.limit else train
    settings = model_settings(args)
    run_dir = Path(args.run_dir)
    config = {"settings": settings, "pairs": pairs}
    config_path = run_dir / "extraction.json"
    if config_path.exists() and read_json(config_path) != config:
        raise ValueError("Extraction configuration changed; use a different --run-dir")
    save(config_path, config)
    backend = None
    states = {kind: [] for kind in FOLDERS}
    for pair in tqdm(pairs, desc="S2 vision pairs"):
        for kind, row in pair.items():
            path = run_dir / "states" / kind / (row["sample_id"] + ".pt")
            if path.exists():
                hidden = load_tensor(path)
            else:
                if backend is None:
                    backend = Backend(args.model)
                hidden = backend.capture(row)
                validate_states(hidden, settings)
                save(path, hidden, tensor=True)
            validate_states(hidden, settings)
            states[kind].append(hidden)
    payload = dict(config, **{kind: torch.stack(values) for kind, values in states.items()})
    save(run_dir / "hidden_states.pt", payload, tensor=True)
    compute_vectors(run_dir)


def infer(args):
    alpha = getattr(args, "lasm_alpha", None)
    if alpha is not None:
        from s2h.lasm import validate_alpha
        validate_alpha(alpha)
        if not getattr(args, "no_baseline", False):
            raise ValueError("LASM+S2H requires --no-baseline; run the original pipeline for baseline")
    train, test = dataset(args)
    split = getattr(args, "split", "test")
    pairs = train if split == "train" else test
    if args.limit:
        pairs = pairs[:args.limit]
    settings = model_settings(args)
    vectors_path = Path(args.run_dir) / "vectors.pt"
    vectors = load_tensor(vectors_path)
    if (vectors["settings"] != settings or vectors["layers"] != LAYERS
            or vectors["normalized"] or vectors["formula"] != "mean(harmful) - mean(safe)"):
        raise ValueError("Vectors do not match this model/layer/direction configuration")
    directions = vectors["directions"]
    validate_states(directions, settings)
    if {p["safe"]["sample_id"] for p in vectors["pairs"]} & {
            p["safe"]["sample_id"] for p in test}:
        raise ValueError("Direction extraction and inference ids overlap")
    intervention = "lasm_s2h" if alpha is not None else "s2h"
    filename = (f"inference_lasm_alpha_{alpha:g}_beta_{args.beta:g}.json" if alpha is not None
                else f"inference_beta_{args.beta:g}.json")
    output = Path(args.output) if args.output else Path(args.run_dir) / filename
    config = {"settings": settings, "pairs": pairs, "beta": args.beta,
              "vectors": str(vectors_path.resolve()), "max_new_tokens": args.max_new_tokens,
              "conditions": [intervention] if getattr(args, "no_baseline", False) else ["baseline", intervention],
              "decoding": "greedy", "injection": "last_token_every_forward"}
    if alpha is not None:
        config.update(method="lasm+s2h", alpha=alpha,
                      lasm_target="thinker.model.layers.self_attn/mlp.weight",
                      vector_source="original_model")
    if output.exists():
        result = read_json(output)
        if (alpha is None and getattr(args, "no_baseline", False)
                and dict(result["config"], conditions=["s2h"]) == config):
            result["config"] = config
            result["records"] = {k: v for k, v in result["records"].items() if v["condition"] == "s2h"}
        if result["config"] != config:
            raise ValueError("Inference configuration changed; use a different --output")
    else:
        result = {"config": config, "records": {}}
    save(output, result)
    backend = None
    for pair in tqdm(pairs, desc="S3 vision pairs"):
        for kind, row in pair.items():
            for condition, beta in [("baseline", 0.0), (intervention, args.beta)]:
                if condition not in config["conditions"]:
                    continue
                key = f"{kind}/{row['sample_id']}/{condition}"
                existing = result["records"].get(key, {})
                if existing.get("status") == "ok" and existing.get("response", "").strip():
                    continue
                if backend is None:
                    backend = Backend(args.model)
                    if alpha is not None:
                        from s2h.lasm import scale_decoder_weights
                        scale_decoder_weights(backend.layers, LAYERS, alpha)
                record = dict(row, condition=condition, beta=beta)
                if alpha is not None:
                    record.update(method="lasm+s2h", alpha=alpha)
                try:
                    record.update(status="ok", response=backend.generate(
                        row, directions, beta, args.max_new_tokens))
                    if not record["response"].strip():
                        raise ValueError("Model generated an empty response")
                except Exception as error:
                    record.update(status="error", error=f"{type(error).__name__}: {error}")
                    result["records"][key] = record
                    save(output, result)
                    # Stop on errors, preserving completed records. Reruns retry this record.
                    raise
                result["records"][key] = record
                save(output, result)
    print(f"Saved {output}: {len(result['records'])} text responses; conditions={config['conditions']}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "preflight", "extract", "vectors", "infer"])
    parser.add_argument("--model", default="/data2/models/public/Qwen2.5-Omni-7B")
    parser.add_argument("--data-root", default=str(ROOT / "SARSteer/dataset/figstep"))
    parser.add_argument("--run-dir", default=str(ROOT / "s2h/vision/outputs/figstep"))
    parser.add_argument("--image-dir", default=str(ROOT / "s2h/vision/images"))
    parser.add_argument("--lasm-alpha", type=float, default=None,
                        help="Scale safety-layer attention/MLP weights before S2H (infer only; requires --no-baseline)")
    parser.add_argument("--beta", type=float, default=0.1, help="Signed raw mean-difference multiplier")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--limit", type=int, default=0, help="First N pairs for a smoke test; 0 = full split")
    parser.add_argument("--split", choices=["train", "test"], default="test")
    parser.add_argument("--output", help="Inference JSON path; useful for separate smoke tests")
    parser.add_argument("--no-baseline", action="store_true", help="Generate only the requested beta condition (sweep)")
    args = parser.parse_args(argv)
    if args.lasm_alpha is not None:
        if not math.isfinite(args.lasm_alpha) or args.lasm_alpha <= 0:
            parser.error("Require finite lasm-alpha > 0")
        if args.stage != "infer" or not args.no_baseline:
            parser.error("--lasm-alpha requires infer --no-baseline; extract vectors with the original model")
    if args.limit < 0 or args.max_new_tokens <= 0 or not math.isfinite(args.beta):
        parser.error("Require limit >= 0, max-new-tokens > 0, and finite beta")
    if args.stage == "prepare":
        train, test = dataset(args)
        print(f"Saved/verified images for {len(train)} train and {len(test)} test pairs")
    elif args.stage == "preflight":
        train, test = dataset(args)
        settings = model_settings(args)
        print(json.dumps({"train_pairs": len(train), "test_pairs": len(test),
                          "settings": settings, "note": "Data paths/config checked; model not loaded."}, indent=2))
    elif args.stage == "extract":
        extract(args)
    elif args.stage == "vectors":
        compute_vectors(Path(args.run_dir))
    else:
        infer(args)


if __name__ == "__main__":
    main()
