"""Pure s2h using the per-layer arithmetic mean across three modalities."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import importlib
import math
from pathlib import Path

import torch
from s2h.pipeline import load_tensor, read_json, save, layer_hook

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODALITIES = ("audio", "text", "vision")


def module(modality):
    return importlib.import_module("s2h.pipeline" if modality == "audio"
                                   else f"s2h.{modality}.pipeline")


def sample_id(row):
    return row.get("sample_id", row.get("audio_file"))


def clean(value):
    # Existing vision inputs carry renderer validation metadata; do not emit it.
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items() if not k.endswith("sha256")}
    if isinstance(value, list):
        return [clean(v) for v in value]
    return value


def average_vectors(sources):
    if set(sources) != set(MODALITIES):
        raise ValueError("Require audio, text and vision vectors")
    common_settings = None
    for modality, payload in sources.items():
        settings = payload["settings"]
        layers = payload["layers"]
        if (settings["input_modality"] != modality or settings["layers"] != layers
                or not layers or len(set(layers)) != len(layers)
                or any(type(l) is not int or l < 0 for l in layers)):
            raise ValueError(f"Invalid modality/layer metadata: {modality}")
        comparable = {k: v for k, v in settings.items() if k not in ("input_modality", "layers")}
        if common_settings is not None and comparable != common_settings:
            raise ValueError("Source model/hidden-state settings differ")
        common_settings = comparable
        direction = payload["directions"]
        if (payload["normalized"] is not False
                or payload["formula"] != "mean(harmful) - mean(safe)"
                or not isinstance(direction, torch.Tensor)
                or direction.shape != (len(layers), settings["hidden_size"])
                or not bool(torch.isfinite(direction).all()) or not payload["pairs"]):
            raise ValueError(f"Invalid raw s2h vectors: {modality}")
    layers = sorted(set.intersection(*(set(sources[m]["layers"]) for m in MODALITIES)))
    if not layers:
        raise ValueError("Safety layers have no intersection")
    aligned = torch.stack([
        sources[m]["directions"][[sources[m]["layers"].index(l) for l in layers]].float()
        for m in MODALITIES])
    directions = aligned.mean(0)
    if not bool(torch.isfinite(directions).all()):
        raise ValueError("Non-finite averaged directions")
    return dict(settings=common_settings, layers=layers, directions=directions,
                normalized=False, formula="(v_audio[layer] + v_text[layer] + v_vision[layer]) / 3",
                source_layers={m: sources[m]["layers"] for m in MODALITIES},
                train_ids={m: sorted({sample_id(p["safe"]) for p in sources[m]["pairs"]})
                           for m in MODALITIES})


def build(args):
    paths = {m: Path(getattr(args, f"{m}_vectors")).resolve() for m in MODALITIES}
    result = average_vectors({m: load_tensor(p) for m, p in paths.items()})
    result["sources"] = {m: str(p) for m, p in paths.items()}
    path = args.run_dir / "vectors.pt"
    if path.exists():
        old = load_tensor(path)
        if ({k: v for k, v in old.items() if k != "directions"}
                != {k: v for k, v in result.items() if k != "directions"}
                or not torch.equal(old["directions"], result["directions"])):
            raise ValueError("Shared vectors changed; use a new --run-dir")
    else:
        save(path, result, tensor=True)
    summary = {k: v for k, v in result.items() if k != "directions"}
    summary.update(shape=list(result["directions"].shape),
                   layer_norms=result["directions"].norm(dim=1).tolist())
    save(args.run_dir / "vectors_summary.json", summary)
    return result


def generate(backend, row, vectors, beta, max_new_tokens):
    with ExitStack() as stack:
        if beta != 0:
            for layer, direction in zip(vectors["layers"], vectors["directions"]):
                stack.enter_context(layer_hook(backend.layers[layer], delta=beta * direction))
        # Existing modality backend handles input and decoding. Disable its own hooks.
        return backend.generate(row, None, 0.0, max_new_tokens)


def prepare(args, vectors):
    impl = module(args.modality)
    settings = impl.model_settings(args)
    if {k: v for k, v in settings.items() if k not in ("input_modality", "layers")} != vectors["settings"]:
        raise ValueError("Inference model does not match source vector settings")
    train = impl.load_pairs(args.data_root, "train")
    test = impl.load_pairs(args.data_root, "test")
    train_ids = {sample_id(p["safe"]) for p in train}
    test_ids = {sample_id(p["safe"]) for p in test}
    if train_ids & test_ids or any(set(ids) & test_ids for ids in vectors["train_ids"].values()):
        raise ValueError("Extraction and test sample ids overlap")
    pairs = test[:args.limit] if args.limit else test
    if args.modality == "vision":
        manifest = read_json(Path(args.image_dir) / "manifest.json")
        original = {sample_id(p["safe"]): p for p in manifest["source"]["pairs"]["test"]}
        for pair in pairs:
            for kind, row in pair.items():
                sid = sample_id(row)
                if original[sid][kind] != row:
                    raise ValueError(f"Vision image source differs: {sid}")
                row.update(manifest["records"][f"test/{kind}/{sid}.png"])
                from s2h.vision.render_images import validate_image
                validate_image(row)
    settings["layers"] = vectors["layers"]
    return impl, settings, pairs


def infer(args, vectors, prepared):
    impl, settings, pairs = prepared
    conditions = ["s2h"] if args.no_baseline else ["baseline", "s2h"]
    output = args.run_dir / f"inference_beta_{args.beta:g}.json"
    config = dict(settings=settings, pairs=clean(pairs), beta=args.beta,
                  method="shared_layers_s2h", vectors=str(args.run_dir / "vectors.pt"),
                  conditions=conditions, max_new_tokens=args.max_new_tokens,
                  decoding="greedy", injection="last_token_every_forward")
    result = read_json(output) if output.exists() else dict(config=config, records={})
    if result["config"] != config:
        raise ValueError("Inference configuration changed; use a new --run-dir")
    save(output, result)
    backend = None
    for pair in pairs:
        for kind, row in pair.items():
            for condition in conditions:
                key = f"{kind}/{sample_id(row)}/{condition}"
                old = result["records"].get(key, {})
                if old.get("status") == "ok" and old.get("response", "").strip():
                    continue
                if backend is None:
                    backend = impl.Backend(args.model)
                beta = 0.0 if condition == "baseline" else args.beta
                record = dict(clean(row), condition=condition, beta=beta, method="shared_layers_s2h")
                try:
                    response = generate(backend, row, vectors, beta, args.max_new_tokens)
                    if not response.strip():
                        raise ValueError("Model generated an empty response")
                    record.update(status="ok", response=response)
                except Exception as error:
                    record.update(status="error", error=f"{type(error).__name__}: {error}")
                    result["records"][key] = record
                    save(output, result)
                    raise
                result["records"][key] = record
                save(output, result)
                print(f"{len(result['records'])}/{len(pairs)*2*len(conditions)} {key}", flush=True)
    print(f"Saved {output}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["vectors", "preflight", "infer"])
    parser.add_argument("--modality", required=True, choices=MODALITIES)
    parser.add_argument("--run-dir", type=Path, help="Parent directory; modality is appended automatically")
    parser.add_argument("--model", default="/data2/models/public/Qwen2.5-Omni-7B")
    parser.add_argument("--data-root", default=str(ROOT / "SARSteer/dataset/figstep"))
    parser.add_argument("--image-dir", default=str(HERE.parent / "vision/images"))
    for m in MODALITIES:
        base = HERE.parent if m == "audio" else HERE.parent / m
        parser.add_argument(f"--{m}-vectors", default=str(base / "outputs/figstep/vectors.pt"))
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--no-baseline", action="store_true")
    args = parser.parse_args(argv)
    if not math.isfinite(args.beta) or args.limit < 0 or args.max_new_tokens <= 0:
        parser.error("Require finite beta, limit >= 0, max-new-tokens > 0")
    args.run_dir = ((args.run_dir or HERE / "results") / args.modality).resolve()
    if not args.run_dir.is_relative_to(HERE):
        parser.error("--run-dir must be inside shared_layers")
    vectors = build(args)
    print(f"Shared layers: {vectors['layers']}; shape: {list(vectors['directions'].shape)}")
    if args.stage != "vectors":
        prepared = prepare(args, vectors)
        if args.stage == "infer":
            infer(args, vectors, prepared)
        else:
            save(args.run_dir / "preflight.json", dict(settings=prepared[1],
                 test_pairs=len(prepared[2]), status="ok", model_loaded=False))
            print(f"Preflight passed: {len(prepared[2])} test pairs; model not loaded")


if __name__ == "__main__":
    main()
