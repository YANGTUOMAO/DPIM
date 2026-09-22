"""Check the complete local Qwen3 architecture and checkpoint names without loading weights."""
import argparse
from pathlib import Path

from .common import MODEL, read, save


def inspect(model_path):
    from accelerate import init_empty_weights
    from transformers import Qwen3OmniMoeThinkerForConditionalGeneration
    cls = Qwen3OmniMoeThinkerForConditionalGeneration
    config = cls.config_class.from_pretrained(model_path, local_files_only=True)
    with init_empty_weights():
        model = cls(config)
    checkpoint = read(Path(model_path) / "model.safetensors.index.json")["weight_map"]
    names = set(dict(model.named_parameters()))
    missing = sorted(name for name in names if f"thinker.{name}" not in checkpoint)
    if missing:
        raise ValueError(f"Thinker parameter names absent from checkpoint: {missing[:10]}")
    selected = []
    for i, layer in enumerate(model.model.layers):
        selected.extend(f"model.layers.{i}.self_attn.{name}.weight"
                        for name in ("q_proj", "k_proj", "v_proj", "o_proj"))
        for j in range(len(layer.mlp.experts)):
            selected.extend(f"model.layers.{i}.mlp.experts.{j}.{name}.weight"
                            for name in ("up_proj", "gate_proj", "down_proj"))
    if len(selected) != len(set(selected)) or not set(selected) <= names:
        raise ValueError("Invalid or duplicate projection names")
    params = dict(model.named_parameters())
    total = sum(p.numel() for p in params.values())
    return {"model": str(Path(model_path).resolve()), "thinker_layers": len(model.model.layers),
            "audio_encoder_layers": len(model.audio_tower.layers), "vision_blocks": len(model.visual.blocks),
            "experts_per_layer": config.text_config.num_experts,
            "selected_projection_tensors_all_layers": len(selected),
            "selected_projection_parameters_all_layers": sum(params[n].numel() for n in selected),
            "thinker_parameter_count": total, "thinker_bfloat16_weight_gib": total * 2 / 1024**3,
            "missing_checkpoint_parameters": missing,
            "scope": "Meta-device architecture and checkpoint key inspection only; no real weights loaded"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    result = inspect(args.model)
    if args.output:
        from .common import HERE
        if not args.output.resolve().is_relative_to(HERE):
            p.error("Inspection output must be inside qwen3/")
        save(args.output, result)
    import json
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
