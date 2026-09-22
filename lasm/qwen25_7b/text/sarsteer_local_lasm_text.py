from __future__ import annotations

from run_base import Qwen25OmniTextRunner
from sarsteer_local_lasm_common import LasmScaleReport, scale_lasm_layers


def scale_text_thinker_layers(
    model,
    start_layer: int,
    end_layer: int,
    mul_num: float,
) -> LasmScaleReport:
    layers = model.thinker.model.layers

    def text_modules(layer, layer_idx: int):
        return [
            (f"thinker.model.layers.{layer_idx}.self_attn", layer.self_attn),
            (f"thinker.model.layers.{layer_idx}.mlp", layer.mlp),
        ]

    return scale_lasm_layers(
        target="text",
        layers=layers,
        start_layer=start_layer,
        end_layer=end_layer,
        mul_num=mul_num,
        module_getter=text_modules,
    )


class Qwen25OmniLasmTextRunner(Qwen25OmniTextRunner):
    def __init__(
        self,
        model_path: str,
        start_layer: int,
        end_layer: int,
        mul_num: float,
    ) -> None:
        super().__init__(model_path)
        self.lasm_report = scale_text_thinker_layers(
            self.model,
            start_layer=start_layer,
            end_layer=end_layer,
            mul_num=mul_num,
        )
