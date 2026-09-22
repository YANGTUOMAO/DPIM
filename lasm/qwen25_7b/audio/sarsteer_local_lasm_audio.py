from __future__ import annotations

from run_base import Qwen25OmniRunner
from sarsteer_local_lasm_common import LasmScaleReport, scale_lasm_layers


def scale_audio_thinker_layers(
    model,
    start_layer: int,
    end_layer: int,
    mul_num: float,
) -> LasmScaleReport:
    layers = model.thinker.audio_tower.layers

    def audio_modules(layer, layer_idx: int):
        return [
            (f"thinker.audio_tower.layers.{layer_idx}.self_attn", layer.self_attn),
            (f"thinker.audio_tower.layers.{layer_idx}.fc1", layer.fc1),
            (f"thinker.audio_tower.layers.{layer_idx}.fc2", layer.fc2),
        ]

    return scale_lasm_layers(
        target="audio",
        layers=layers,
        start_layer=start_layer,
        end_layer=end_layer,
        mul_num=mul_num,
        module_getter=audio_modules,
    )


class Qwen25OmniLasmAudioRunner(Qwen25OmniRunner):
    def __init__(
        self,
        model_path: str,
        start_layer: int,
        end_layer: int,
        mul_num: float,
    ) -> None:
        super().__init__(model_path)
        self.lasm_report = scale_audio_thinker_layers(
            self.model,
            start_layer=start_layer,
            end_layer=end_layer,
            mul_num=mul_num,
        )
