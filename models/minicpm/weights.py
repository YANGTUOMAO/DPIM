"""Exactly seven floating projection matrices per selected LLM decoder block."""
import math
import torch


def validate_alpha(alpha):
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError('Require finite alpha > 0')


def projection_parameters(layers, selected):
    selected = list(selected)
    if not selected or len(set(selected)) != len(selected) or any(
            type(i) is not int or not 0 <= i < len(layers) for i in selected):
        raise ValueError('Invalid or duplicate decoder layer selection')
    targets = []
    for i in selected:
        for group, names in [('self_attn', ('q_proj', 'k_proj', 'v_proj', 'o_proj')),
                             ('mlp', ('gate_proj', 'up_proj', 'down_proj'))]:
            for name in names:
                weight = getattr(getattr(layers[i], group), name).weight
                if weight.ndim != 2 or weight.is_meta or not weight.is_floating_point():
                    raise ValueError(f'Expected materialized floating matrix: {i}.{group}.{name}')
                targets.append((f'{i}.{group}.{name}.weight', weight))
    if len({id(p) for _, p in targets}) != 7 * len(selected):
        raise ValueError('Unexpected shared projection parameters')
    return targets


def scale_decoder_weights(layers, selected_layers, alpha=1.1):
    validate_alpha(alpha)
    targets = projection_parameters(layers, selected_layers)
    if any(getattr(p, '_minicpm_lasm_applied', False) for _, p in targets):
        raise RuntimeError('LASM already applied; reload original weights')
    with torch.no_grad():
        for _, p in targets:
            p._minicpm_lasm_applied = True
            p.mul_(alpha)
    return len(targets)

