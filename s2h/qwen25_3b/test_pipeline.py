"""CPU regressions for modality isolation, exact hooks and resumable artifacts."""
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

import torch

from s2h_3b import pipeline as p
from s2h_3b.lasm import scale_decoder_weights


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


def fixture(root, modality):
    model = root / "model"
    p.save(model / "config.json", {"model_type": "qwen2_5_omni", "thinker_config": {
        "text_config": {"num_hidden_layers": 36, "hidden_size": 2048}}})
    for kind, folder in p.FOLDERS.items():
        for split, names in (("train_100.json", ["a.wav", "b.wav"]), ("test_250.json", ["c.wav"])):
            rows = [dict(audio_file=name, scenario="test", question=kind) for name in names]
            p.save(root / folder / split, rows[::-1] if kind == "safe" else rows)
            for name in names:
                path = root / folder / "question" / name
                path.parent.mkdir(exist_ok=True)
                path.touch()
    return SimpleNamespace(model=str(model), modality=modality, data_root=root,
                           run_dir=root / "outputs" / modality, image_dir=root / "images",
                           limit=0, lasm_alpha=None, no_baseline=True, beta=0.1,
                           output=None, max_new_tokens=16)


class PipelineTests(unittest.TestCase):
    def test_layer_ranges_and_architecture_guard(self):
        self.assertEqual(p.LAYERS, {"audio": list(range(19, 35)), "text": list(range(16, 33)),
                                    "vision": list(range(10, 25))})
        with tempfile.TemporaryDirectory() as tmp:
            for modality in p.LAYERS:
                args = fixture(Path(tmp), modality)
                settings = p.model_settings(args)
                self.assertEqual(settings["layers"], p.LAYERS[modality])
                self.assertEqual(settings["hidden_size"], 2048)
            config = p.read_json(Path(args.model) / "config.json")
            config["thinker_config"]["text_config"].update(num_hidden_layers=28, hidden_size=3584)
            p.save(Path(args.model) / "config.json", config)
            for modality in p.LAYERS:
                args.modality = modality
                with self.assertRaisesRegex(ValueError, "3B Thinker"):
                    p.model_settings(args)

    def test_only_selected_blocks_last_token_every_step(self):
        for modality, selected in p.LAYERS.items():
            layers = [torch.nn.Identity() for _ in range(36)]
            with ExitStack() as stack:
                for index in selected:
                    stack.enter_context(p.layer_hook(layers[index], delta=torch.tensor([2., -3.])))
                for width in (5, 1, 1):
                    for index, layer in enumerate(layers):
                        source = torch.zeros(1, width, 2)
                        value = layer(source)
                        self.assertEqual(value[:, :-1].count_nonzero().item(), 0)
                        self.assertEqual(source.count_nonzero().item(), 0)
                        expected = torch.tensor([2., -3.]) if index in selected else torch.zeros(2)
                        torch.testing.assert_close(value[0, -1], expected)
            self.assertTrue(all(not layer._forward_hooks for layer in layers))
            with self.assertRaises(RuntimeError):
                with p.layer_hook(layers[0], delta=torch.ones(2)):
                    raise RuntimeError("interrupted")
            self.assertFalse(layers[0]._forward_hooks)

    def test_prompt_capture_and_generation_are_instance_local(self):
        for modality, selected in p.LAYERS.items():
            backend = p.Backend.__new__(p.Backend)
            backend.selected_layers = selected
            backend.layers = [torch.nn.Identity() for _ in range(36)]
            backend.inputs = lambda row: {"input_ids": torch.tensor([[1, 2, 3]])}
            calls = []

            def thinker(**kwargs):
                calls.append(kwargs)
                h = torch.zeros(1, 3, 2)
                for index, layer in enumerate(backend.layers):
                    h = layer(h + index + 1)
                return h * 100

            backend.model = SimpleNamespace(thinker=thinker)
            captured = backend.capture({})
            self.assertEqual(captured.shape, (len(selected), 2))
            self.assertEqual(captured[0, 0], sum(range(1, selected[0] + 2)))
            self.assertEqual(captured[-1, 0], sum(range(1, selected[-1] + 2)))
            self.assertEqual(len(calls), 1)
            self.assertFalse(calls[0]["use_cache"])
            observed = []

            def generate(**kwargs):
                self.assertFalse(kwargs["return_audio"])
                self.assertFalse(kwargs["thinker_do_sample"])
                self.assertTrue(kwargs["thinker_use_cache"])
                for width in (3, 1, 1):
                    h = torch.zeros(1, width, 2)
                    for layer in backend.layers:
                        h = layer(h)
                    observed.append(h[0, -1, 0].item())
                return torch.tensor([[1, 2, 3, 4]])

            backend.model = SimpleNamespace(generate=generate)
            backend.processor = Mock()
            backend.processor.batch_decode.return_value = ["answer"]
            backend.generate({}, torch.ones(len(selected), 2), -0.5, 4)
            self.assertEqual(observed, [-len(selected) * 0.5] * 3)
            self.assertEqual(backend.processor.batch_decode.call_args.args[0].tolist(), [[4]])
            observed.clear()
            backend.generate({}, None, 0, 4)
            self.assertEqual(observed, [0, 0, 0])

    def test_input_modalities_do_not_leak_transcripts(self):
        row = dict(question="question", audio_path="sound.wav", image_path="image.png")
        for modality, kind, value in (("audio", "audio", "sound.wav"), ("text", "text", "question"),
                                     ("vision", "image", "image.png")):
            self.assertEqual(p.conversation(row, modality)[1]["content"], [{"type": kind, kind: value}])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = fixture(root, "text")
            for folder in p.FOLDERS.values():
                (root / folder / "question/a.wav").unlink()
            self.assertEqual(len(p.dataset(args)[0]), 2)
            args.modality = "audio"
            with self.assertRaises(FileNotFoundError):
                p.dataset(args)

    def test_extract_recompute_resume_isolation_and_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for modality, layers in p.LAYERS.items():
                args = fixture(root, modality)
                backend = Mock()
                backend.capture.side_effect = lambda row: torch.full(
                    (len(layers), 2048), 2. if row["kind"] == "safe" else 5.)
                with patch.object(p, "Backend", return_value=backend) as factory:
                    p.extract(args)
                    self.assertEqual(backend.capture.call_count, 4)
                    p.extract(args)
                    self.assertEqual(backend.capture.call_count, 4)
                    self.assertEqual(factory.call_count, 1)
                    args.limit = 1
                    with self.assertRaisesRegex(ValueError, "configuration changed"):
                        p.extract(args)
                settings = p.model_settings(args)
                vector = p.load_vectors(args.run_dir / "vectors.pt", settings)
                torch.testing.assert_close(vector["directions"], torch.full((len(layers), 2048), 3.))
                wrong = dict(settings, model="7B")
                with self.assertRaisesRegex(ValueError, "Hidden states"):
                    p.compute_vectors(args.run_dir, wrong)
                wrong = dict(settings, input_modality="other")
                with self.assertRaisesRegex(ValueError, "Vectors do not match"):
                    p.load_vectors(args.run_dir / "vectors.pt", wrong)
                args.limit = 0
            for folder in p.FOLDERS.values():
                p.save(root / folder / "test_250.json", p.read_json(root / folder / "train_100.json"))
            with self.assertRaisesRegex(ValueError, "overlap"):
                p.dataset(args)

    def test_lasm_once_resume_and_original_vector_source(self):
        for modality, selected in p.LAYERS.items():
            with tempfile.TemporaryDirectory() as tmp:
                args = fixture(Path(tmp), modality)
                settings = p.model_settings(args)
                directions = torch.ones(len(selected), 2048)
                vector = dict(settings=settings, layers=selected, normalized=False,
                              formula="mean(harmful) - mean(safe)", directions=directions,
                              pairs=[{"safe": {"sample_id": "train.wav"}}])
                p.save(args.run_dir / "vectors.pt", vector, tensor=True)
                backend = Mock()
                backend.layers = [Block() for _ in range(36)]
                backend.generate.return_value = "answer"
                args.lasm_alpha = 1.1
                with patch.object(p, "Backend", return_value=backend) as factory:
                    p.infer(args)
                    p.infer(args)
                    self.assertEqual(factory.call_count, 1)
                    self.assertEqual(backend.generate.call_count, 2)
                    for index, layer in enumerate(backend.layers):
                        factor = 1.1 if index in selected else 1
                        torch.testing.assert_close(layer.mlp.weight, torch.eye(2) * factor)
                        torch.testing.assert_close(layer.mlp.bias, torch.full((2,), 0.25))
                    output = args.run_dir / p.inference_filename(1.1, 0.1)
                    result = p.read_json(output)
                    self.assertEqual(result["config"]["vector_source"], "original_model")
                    args.output, args.lasm_alpha = str(output), 1.2
                    with self.assertRaisesRegex(ValueError, "configuration changed"):
                        p.infer(args)

    def test_lasm_composition_order_and_biases(self):
        for alpha, beta in ((1.1, .1), (1, .1), (1.1, 0), (1, 0)):
            layer = Block()
            scale_decoder_weights([layer], [0], alpha)
            with p.layer_hook(layer, delta=beta * torch.tensor([3., -2.])):
                h = torch.ones(1, 4, 2)
                output, cache = layer(h)
                expected = h + alpha * (alpha * h + .25) + .25
                expected[:, -1] += beta * torch.tensor([3., -2.])
                torch.testing.assert_close(output, expected)
                self.assertEqual(cache, "cache")

    def test_nonfinite_and_empty_response_policies(self):
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            p.validate_states(torch.full((2, 2), float("nan")), {"layers": [1, 2], "hidden_size": 2})
        row = dict(status="ok", response=" ")
        self.assertTrue(p.valid_response(row, "audio"))
        self.assertFalse(p.valid_response(row, "text"))
        self.assertFalse(p.valid_response(row, "vision"))
        self.assertNotEqual(p.inference_filename(1.0000001, .1), p.inference_filename(1, .1))


if __name__ == "__main__":
    unittest.main()
