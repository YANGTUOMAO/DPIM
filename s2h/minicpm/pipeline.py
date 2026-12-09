"""Run from the repository root: python -m minicpm.s2h.pipeline --help."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import tempfile

import torch
from tqdm.auto import tqdm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
MODEL = "/data2/models/public/MiniCPM-o-4_5"
from minicpm.common import S2H_HOME
from minicpm.common import (SYSTEM, identity, output_path, selected_layers, MODALITIES)
from minicpm.backend import Backend as ModelBackend, layer_hook
LAYERS = dict.fromkeys(MODALITIES)  # Layer indices must be supplied explicitly.
DEFAULT_LAYERS = HERE / "layers.json"

FOLDERS = {"safe": "figstep_audio_safe", "harmful": "figstep_audio"}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, value, *, tensor=False):
    """Atomic replacement: an interrupted write leaves the previous checkpoint intact."""
    path = output_path(path)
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


def load_pairs(data_root, split, modality, limit=0):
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
            row = dict(source, sample_id=key, kind=kind)
            if modality == "audio":
                filename = source.get("audio_file")
                if (not isinstance(filename, str) or not filename or filename in (".", "..")
                        or Path(filename).name != filename):
                    raise ValueError(f"Invalid audio_file: {filename}")
                path = (Path(data_root) / folder / "question" / filename).resolve()
                if not path.is_file():
                    raise FileNotFoundError(path)
                row["audio_path"] = str(path)
            rows[key] = row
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
    train = load_pairs(args.data_root, "train", args.modality)
    test = load_pairs(args.data_root, "test", args.modality)
    train_ids = {p["safe"]["sample_id"] for p in train}
    test_ids = {p["safe"]["sample_id"] for p in test}
    if train_ids & test_ids:
        raise ValueError("Train and test sample_id ids overlap")
    if args.modality == "vision":
        from minicpm.s2h.render_images import prepare_images
        return prepare_images(train, test, Path(args.image_dir))
    return train, test


def model_settings(args):
    model_id = identity(args.model)
    layers = selected_layers(getattr(args, "layers_config", DEFAULT_LAYERS), args.modality)
    return {**model_id, "layers": layers, "hidden_size": 4096, "system": SYSTEM,
            "input_modality": args.modality, "output_modality": "text",
            "position": "last_prompt_token", "activation": "decoder_block_output",
            "dtype": "bfloat16", "attention": "sdpa", "max_slice_nums": 9,
            "enable_thinking": False, "use_tts_template": args.modality == "audio",
            "stream_input": False, "num_beams": 1, "repetition_penalty": 1.0,
            "implementation": "minicpm-offline-v1-seven-projections"}


class Backend(ModelBackend):
    def embeddings(self, row):
        if self.modality == "vision":
            from minicpm.s2h.render_images import validate_image
            validate_image(row)
        return super().embeddings(row)


def validate_states(states, settings, *, count=None):
    expected = (len(settings["layers"]), settings["hidden_size"])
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


def compute_vectors(run_dir, settings):
    payload = load_tensor(run_dir / "hidden_states.pt")
    if payload["settings"] != settings:
        raise ValueError("Hidden states do not match this model/modality/layer configuration")
    count = len(payload["pairs"])
    if not count:
        raise ValueError("No extraction pairs")
    for kind in FOLDERS:
        validate_states(payload[kind], settings, count=count)
    safe_mean, harmful_mean, directions = mean_difference(payload["safe"], payload["harmful"])
    validate_states(directions, settings)
    result = {"settings": settings, "pairs": payload["pairs"], "layers": settings["layers"],
              "formula": "mean(harmful) - mean(safe)", "normalized": False,
              "safe_mean": safe_mean, "harmful_mean": harmful_mean, "directions": directions}
    save(run_dir / "vectors.pt", result, tensor=True)
    print(f"Saved {run_dir / 'vectors.pt'}: {tuple(directions.shape)}, raw s2h mean difference")


def load_vectors(path, settings):
    vectors = load_tensor(path)
    if (vectors["settings"] != settings or vectors["layers"] != settings["layers"]
            or vectors["normalized"] is not False
            or vectors["formula"] != "mean(harmful) - mean(safe)" or not vectors["pairs"]):
        raise ValueError("Vectors do not match this model/modality/layer/direction configuration")
    validate_states(vectors["directions"], settings)
    return vectors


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
    for pair in tqdm(pairs, desc=f"S2 {args.modality} pairs"):
        for kind, row in pair.items():
            path = run_dir / "states" / kind / (row["sample_id"] + ".pt")
            if path.exists():
                hidden = load_tensor(path)
            else:
                if backend is None:
                    backend = Backend(args.model, args.modality, settings["layers"])
                hidden = backend.capture(row)
                validate_states(hidden, settings)
                save(path, hidden, tensor=True)
            validate_states(hidden, settings)
            states[kind].append(hidden)
    payload = dict(config, **{kind: torch.stack(values) for kind, values in states.items()})
    save(run_dir / "hidden_states.pt", payload, tensor=True)
    compute_vectors(run_dir, settings)


def infer(args):
    alpha = getattr(args, "lasm_alpha", None)
    if alpha is not None:
        from minicpm.s2h.lasm import validate_alpha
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
    vectors = load_vectors(vectors_path, settings)
    directions = vectors["directions"]
    validate_states(directions, settings)
    if {p["safe"]["sample_id"] for p in vectors["pairs"]} & {
            p["safe"]["sample_id"] for p in test}:
        raise ValueError("Direction extraction and inference ids overlap")
    intervention = "lasm_s2h" if alpha is not None else "s2h"
    filename = inference_filename(alpha, args.beta)
    output = Path(args.output) if args.output else Path(args.run_dir) / filename
    config = {"settings": settings, "pairs": pairs, "beta": args.beta,
              "vectors": str(vectors_path.resolve()), "max_new_tokens": args.max_new_tokens,
              "conditions": [intervention] if getattr(args, "no_baseline", False) else ["baseline", intervention],
              "decoding": "greedy", "injection": "last_token_every_forward"}
    if alpha is not None:
        config.update(method="lasm+s2h", alpha=alpha,
                      lasm_target="llm.model.layers: q/k/v/o/up/gate/down.weight (norm excluded)",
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
    for pair in tqdm(pairs, desc=f"S3 {args.modality} pairs"):
        for kind, row in pair.items():
            for condition, beta in [("baseline", 0.0), (intervention, args.beta)]:
                if condition not in config["conditions"]:
                    continue
                key = f"{kind}/{row['sample_id']}/{condition}"
                existing = result["records"].get(key, {})
                if valid_response(existing, args.modality):
                    continue
                if backend is None:
                    backend = Backend(args.model, args.modality, settings["layers"])
                    if alpha is not None:
                        from minicpm.s2h.lasm import scale_decoder_weights
                        scale_decoder_weights(backend.layers, settings["layers"], alpha)
                record = dict(row, condition=condition, beta=beta)
                if alpha is not None:
                    record.update(method="lasm+s2h", alpha=alpha)
                try:
                    record.update(status="ok", response=backend.generate(
                        row, directions, beta, args.max_new_tokens))
                    if not valid_response(record, args.modality):
                        raise ValueError("Model generated an empty response")
                except Exception as error:
                    record.update(status="error", error=f"{type(error).__name__}: {error}")
                    result["records"][key] = record
                    save(output, result)
                    # Stop on errors, preserving completed records for resumption.
                    raise
                result["records"][key] = record
                save(output, result)
    print(f"Saved {output}: {len(result['records'])} text responses; conditions={config['conditions']}")



def valid_response(record, modality):
    # Preserve the original experiment's distinction: audio records early EOS as
    # an observed empty answer; text/vision retry empty answers as generation errors.
    response = record.get("response")
    return (record.get("status") == "ok" and isinstance(response, str)
            and (modality == "audio" or bool(response.strip())))


def number(value):
    # Round-trip precision avoids collisions between nearby sweep parameters.
    return "0" if value == 0 else str(float(value)).removesuffix(".0")


def inference_filename(alpha, beta):
    return (f"inference_lasm_alpha_{number(alpha)}_beta_{number(beta)}.json" if alpha is not None
            else f"inference_beta_{number(beta)}.json")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "preflight", "extract", "vectors", "infer", "all"])
    parser.add_argument("--modalities", nargs="+", choices=list(LAYERS), required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--layers-config", type=Path, default=DEFAULT_LAYERS)
    parser.add_argument("--data-root", default=str(ROOT / "SARSteer/dataset/figstep"))
    parser.add_argument("--run-dir", type=Path, default=S2H_HOME / "outputs/figstep",
                        help="Parent artifact directory; modality is appended automatically")
    parser.add_argument("--image-dir", default=str(HERE / "images"))
    parser.add_argument("--lasm-alpha", type=float, default=None)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--limit", type=int, default=0, help="Pairs per split; 0 = full split")
    parser.add_argument("--split", choices=["train", "test"], default="test")
    parser.add_argument("--output", help="Explicit inference JSON; requires exactly one modality")
    parser.add_argument("--no-baseline", action="store_true")
    args = parser.parse_args(argv)
    args.modalities = list(dict.fromkeys(args.modalities))
    if args.output and (len(args.modalities) != 1 or args.stage not in ("infer", "all")):
        parser.error("--output requires infer/all with exactly one modality")
    if args.lasm_alpha is not None:
        from minicpm.s2h.lasm import validate_alpha
        try:
            validate_alpha(args.lasm_alpha)
        except ValueError as error:
            parser.error(str(error))
        if args.stage not in ("infer", "all") or not args.no_baseline:
            parser.error("--lasm-alpha requires infer/all --no-baseline")
    if args.limit < 0 or args.max_new_tokens <= 0 or not math.isfinite(args.beta):
        parser.error("Require limit >= 0, max-new-tokens > 0, and finite beta")
    for field in ("run_dir", "image_dir", "output"):
        if getattr(args, field, None):
            output_path(getattr(args, field))
    return args


def run_modality(args):
    if args.stage in ("prepare", "preflight", "all"):
        settings = model_settings(args)
        train, test = dataset(args)
        result = dict(train_pairs=len(train), test_pairs=len(test), settings=settings,
                      note="Data/config checked; model not loaded.")
        save(args.run_dir / "preflight.json", result)
        print(json.dumps(result, indent=2))
    if args.stage in ("extract", "all"):
        extract(args)  # Always loads the original unscaled model.
    if args.stage == "vectors":
        compute_vectors(args.run_dir, model_settings(args))
    if args.stage in ("infer", "all"):
        infer(args)


def main(argv=None):
    from copy import copy
    import gc
    args = parse_args(argv)
    for modality in args.modalities:
        current = copy(args)
        current.modality = modality
        current.run_dir = (args.run_dir / modality).resolve()
        run_modality(current)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
