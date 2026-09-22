"""LASM weight scaling for the Thinker decoder, shared by all input modalities."""
import math

import torch


def validate_alpha(alpha):
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("Require finite alpha > 0")


def scale_decoder_weights(layers, selected_layers, alpha=1.1):
    """Scale attention/MLP weights once, before generation and output steering.

    Mirrors LASM's weight-only rule: biases, norms and residuals are untouched.
    This modifies only the loaded model, never its on-disk checkpoint.
    """
    validate_alpha(alpha)
    selected_layers = list(selected_layers)
    if not selected_layers or any(i < 0 or i >= len(layers) for i in selected_layers):
        raise ValueError("Invalid or empty safety-layer selection")
    parameters = {}
    # Validate and collect all targets before modifying any weight.
    for index in selected_layers:
        for name in ("self_attn", "mlp"):
            module = getattr(layers[index], name)
            weights = [p for key, p in module.named_parameters() if key.endswith("weight")]
            if not weights:
                raise ValueError(f"No weight tensors in safety layer {index}.{name}")
            parameters.update((id(p), p) for p in weights)
    if alpha != 1:
        with torch.no_grad():
            for parameter in parameters.values():
                parameter.mul_(alpha)
    return len(parameters)
