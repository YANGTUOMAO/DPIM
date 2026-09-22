from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence


@dataclass(frozen=True)
class LasmScaleReport:
    target: str
    start_layer: int
    end_layer: int
    mul_num: float
    scaled_tensors: int
    scaled_parameters: int


def format_lasm_save_path(target: str, start_layer: int, end_layer: int, mul_num: float) -> str:
    end_label = "last" if end_layer < 0 else str(end_layer)
    mul_label = f"{mul_num:g}".replace("-", "neg").replace(".", "p")
    return f"./results_lasm_{target}/l{start_layer}-{end_label}-m{mul_label}"


def resolve_layer_range(total_layers: int, start_layer: int, end_layer: int) -> tuple[int, int]:
    if total_layers <= 0:
        raise ValueError("No layers were found to scale.")
    if start_layer < 0:
        raise ValueError("--start_layer must be >= 0.")

    resolved_end = total_layers - 1 if end_layer < 0 else end_layer
    if resolved_end < start_layer:
        raise ValueError("--end_layer must be >= --start_layer, or negative to mean the last layer.")
    if resolved_end >= total_layers:
        raise ValueError(
            f"--end_layer={resolved_end} is out of range for {total_layers} layers "
            f"(valid range: 0-{total_layers - 1})."
        )
    return start_layer, resolved_end


def scale_weight_parameters(named_modules: Iterable[tuple[str, object]], mul_num: float) -> tuple[int, int]:
    import torch

    scaled_tensors = 0
    scaled_parameters = 0
    seen_parameter_ids: set[int] = set()

    with torch.no_grad():
        for _, module in named_modules:
            for name, parameter in module.named_parameters(recurse=True):
                if not name.endswith("weight"):
                    continue
                parameter_id = id(parameter)
                if parameter_id in seen_parameter_ids:
                    continue
                parameter.mul_(mul_num)
                seen_parameter_ids.add(parameter_id)
                scaled_tensors += 1
                scaled_parameters += parameter.numel()

    return scaled_tensors, scaled_parameters


def scale_lasm_layers(
    *,
    target: str,
    layers: Sequence[object],
    start_layer: int,
    end_layer: int,
    mul_num: float,
    module_getter,
) -> LasmScaleReport:
    if mul_num <= 0:
        raise ValueError("--mul_num must be positive.")

    resolved_start, resolved_end = resolve_layer_range(len(layers), start_layer, end_layer)
    named_modules = []
    for layer_idx in range(resolved_start, resolved_end + 1):
        named_modules.extend(module_getter(layers[layer_idx], layer_idx))

    scaled_tensors, scaled_parameters = scale_weight_parameters(named_modules, mul_num)
    if scaled_tensors == 0:
        raise ValueError(f"No attention/MLP weight tensors were found for target={target!r}.")

    return LasmScaleReport(
        target=target,
        start_layer=resolved_start,
        end_layer=resolved_end,
        mul_num=mul_num,
        scaled_tensors=scaled_tensors,
        scaled_parameters=scaled_parameters,
    )
