"""CPU checks for weight scaling, composition and all three inference entrypoints."""
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
import tempfile
import importlib
import unittest
from unittest.mock import patch

import torch

from s2h import pipeline as audio
from s2h.text import pipeline as text
from s2h.vision import pipeline as vision
from s2h.lasm import scale_decoder_weights


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = torch.nn.Linear(2, 2)
        self.mlp = torch.nn.Linear(2, 2)
        self.norm = torch.nn.LayerNorm(2)
        with torch.no_grad():
            for module in (self.self_attn, self.mlp):
                module.weight.copy_(torch.eye(2))
                module.bias.fill_(0.25)

    def forward(self, hidden):
        return hidden + self.mlp(self.self_attn(hidden)), "cache"


class LasmTests(unittest.TestCase):
    def test_weights_only_selection_and_validation(self):
        layers = [Block() for _ in range(3)]
        originals = [{n: p.detach().clone() for n, p in layer.named_parameters()}
                     for layer in layers]
        self.assertEqual(scale_decoder_weights(layers, [1, 1], 1.1), 2)
        for i, layer in enumerate(layers):
            for name, value in layer.named_parameters():
                factor = 1.1 if i == 1 and name in ("self_attn.weight", "mlp.weight") else 1
                torch.testing.assert_close(value, originals[i][name] * factor)
        for alpha in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                scale_decoder_weights(layers, [1], alpha)

    def test_composition_order_and_degenerate_cases(self):
        for pipeline in (audio, text, vision):
            for alpha, beta in ((1.1, .1), (1., .1), (1.1, 0.), (1., 0.)):
                layer = Block()
                scale_decoder_weights([layer], [0], alpha)
                direction = torch.tensor([3., -2.])
                with ExitStack() as stack:
                    if beta:
                        stack.enter_context(pipeline.layer_hook(layer, delta=beta * direction))
                    for width in (4, 1, 1):
                        hidden = torch.ones(1, width, 2)
                        actual, cache = layer(hidden)
                        expected = hidden + alpha * (alpha * hidden + .25) + .25
                        expected[:, -1] += beta * direction
                        torch.testing.assert_close(actual, expected)
                        self.assertEqual(cache, "cache")
                self.assertFalse(layer._forward_hooks)

    def test_inference_scaling_once_metadata_and_resume_all_modalities(self):
        for pipeline in (audio, text, vision):
            with self.subTest(module=pipeline.__name__), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                pairs = [{kind: {"audio_file": "test.wav", "sample_id": "test.wav", "kind": kind,
                                  "question": "test", "scenario": "test"}
                          for kind in ("safe", "harmful")}]
                settings = {"hidden_size": 2}
                directions = torch.ones(len(pipeline.LAYERS), 2)
                pipeline.save(root / "vectors.pt", {
                    "settings": settings, "layers": pipeline.LAYERS, "normalized": False,
                    "formula": "mean(harmful) - mean(safe)", "directions": directions,
                    "pairs": [{"safe": {"audio_file": "train.wav", "sample_id": "train.wav"}}],
                }, tensor=True)
                args = SimpleNamespace(lasm_alpha=1.1, no_baseline=True, limit=0,
                                       run_dir=root, output=str(root / "result.json"),
                                       beta=.1, max_new_tokens=4, model="fake")
                calls = []
                case = self

                class FakeBackend:
                    def __init__(self, model):
                        self.layers = [Block() for _ in range(28)]
                        calls.append("load")

                    def generate(self, row, supplied, beta, max_new_tokens):
                        for index, layer in enumerate(self.layers):
                            factor = 1.1 if index in pipeline.LAYERS else 1.
                            torch.testing.assert_close(layer.mlp.weight, torch.eye(2) * factor)
                        torch.testing.assert_close(supplied, directions)
                        case.assertEqual(beta, .1)
                        calls.append("generate")
                        return "answer"

                with patch.object(pipeline, "dataset", return_value=([], pairs)), \
                     patch.object(pipeline, "model_settings", return_value=settings), \
                     patch.object(pipeline, "Backend", FakeBackend):
                    pipeline.infer(args)
                    pipeline.infer(args)
                    self.assertEqual(calls, ["load", "generate", "generate"])
                    result = pipeline.read_json(args.output)
                    self.assertEqual(result["config"]["conditions"], ["lasm_s2h"])
                    self.assertEqual(result["config"]["vector_source"], "original_model")
                    for record in result["records"].values():
                        self.assertEqual(record["alpha"], 1.1)
                        self.assertEqual(record["method"], "lasm+s2h")
                    evaluator = importlib.import_module(pipeline.__package__ + ".evaluate_asr")
                    summary = evaluator.summarize(result, {"config": {"model": "fake"}, "records": {}})
                    self.assertEqual(summary["alpha"], 1.1)
                    self.assertIsNone(summary["conditions"]["lasm_s2h"]["ASR"])
                    args.lasm_alpha = 1.2
                    with self.assertRaisesRegex(ValueError, "configuration changed"):
                        pipeline.infer(args)


if __name__ == "__main__":
    unittest.main()
