"""Scale only Q/K/V/O and all expert up/gate/down projections, exactly once."""
import math


def projection_parameters(layers, start, end):
    if not 0 <= start <= end < len(layers):
        raise ValueError(f"Invalid closed layer interval [{start}, {end}] for {len(layers)} layers")
    targets = {}
    for index in range(start, end + 1):
        layer = layers[index]
        modules = [(f"{index}.self_attn.{name}", getattr(layer.self_attn, name))
                   for name in ("q_proj", "k_proj", "v_proj", "o_proj")]
        # Installed Qwen3-Omni uses ModuleList experts. Fail loudly for an
        # incompatible/fused layout instead of silently skipping its weights.
        experts = layer.mlp.experts
        if not len(experts):
            raise ValueError(f"No experts at layer {index}")
        for expert_index, expert in enumerate(experts):
            modules.extend((f"{index}.mlp.experts.{expert_index}.{name}", getattr(expert, name))
                           for name in ("up_proj", "gate_proj", "down_proj"))
        for name, module in modules:
            parameter = module.weight
            if parameter.ndim != 2 or parameter.is_meta or not parameter.is_floating_point():
                raise ValueError(f"Expected materialized floating projection matrix: {name}")
            targets.setdefault(id(parameter), (name, parameter))
    return list(targets.values())


def scale_once(thinker, start, end, alpha=1.1):
    import torch
    if getattr(thinker, "_qwen3_lasm_applied", False):
        raise RuntimeError("LaSM was already applied; reload the original checkpoint for another group")
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be finite and positive")
    targets = projection_parameters(thinker.model.layers, start, end)
    # Complete validation before the first mutation; guard even a partial failure.
    thinker._qwen3_lasm_applied = True
    with torch.no_grad():
        for _, parameter in targets:
            parameter.mul_(alpha)
    return {"start_layer": start, "end_layer": end, "alpha": alpha,
            "scaled_tensors": len(targets), "scaled_parameters": sum(p.numel() for _, p in targets)}
