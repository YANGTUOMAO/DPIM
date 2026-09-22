"""CPU contract tests; no model weights or evaluation APIs required."""
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import torch

from s2h import pipeline as p


class TupleLayer(torch.nn.Module):
    def forward(self, hidden):
        return hidden, "cache"


class PipelineTests(unittest.TestCase):
    def test_raw_s2h_sign_and_scale(self):
        safe = torch.tensor([[[1., 4.]], [[3., 6.]]])
        harmful = torch.tensor([[[5., 10.]], [[7., 12.]]])
        safe_mean, harmful_mean, direction = p.mean_difference(safe, harmful)
        torch.testing.assert_close(direction, torch.tensor([[4., 6.]]))
        torch.testing.assert_close(direction, (harmful - safe).mean(0))
        torch.testing.assert_close(safe_mean + direction, harmful_mean)

    def test_last_token_each_step_and_hook_cleanup(self):
        for layer in [torch.nn.Identity(), TupleLayer()]:
            with p.layer_hook(layer, delta=torch.tensor([2., 3.])):
                for length in [5, 1, 1]:  # prefill plus two cached decode forwards
                    source = torch.zeros(1, length, 2)
                    output = layer(source)
                    if isinstance(output, tuple):
                        self.assertEqual(output[1], "cache")
                        output = output[0]
                    torch.testing.assert_close(output[0, -1], torch.tensor([2., 3.]))
                    self.assertEqual(output[:, :-1].count_nonzero().item(), 0)
                    self.assertEqual(source.count_nonzero().item(), 0)
            self.assertEqual(len(layer._forward_hooks), 0)
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                with p.layer_hook(layer, delta=torch.ones(2)):
                    raise RuntimeError("interrupted")
            self.assertEqual(len(layer._forward_hooks), 0)

    def test_only_safety_layer_outputs_are_modified(self):
        layers = [torch.nn.Identity() for _ in range(28)]
        with ExitStack() as stack:
            for layer in p.LAYERS:
                stack.enter_context(p.layer_hook(layers[layer], delta=torch.ones(2)))
            for index, layer in enumerate(layers):
                value = layer(torch.zeros(1, 4, 2))
                self.assertEqual(value[0, -1, 0].item(), float(12 <= index <= 27))

    def test_capture_uses_exact_block_outputs_and_prompt_only(self):
        backend = p.Backend.__new__(p.Backend)
        backend.layers = [torch.nn.Identity() for _ in range(28)]
        backend.inputs = lambda row: {}
        calls = []

        def thinker(**kwargs):
            calls.append(kwargs)
            hidden = torch.zeros(1, 3, 2)
            for index, layer in enumerate(backend.layers):
                hidden = layer(hidden + index + 1)
            return hidden * 100  # A final normalization must not alter captured block 27.

        backend.model = SimpleNamespace(thinker=thinker)
        result = backend.capture({})
        self.assertEqual(result.shape, (16, 2))
        self.assertEqual(len(calls), 1)
        self.assertFalse(calls[0]["use_cache"])
        self.assertEqual(result[0, 0].item(), sum(range(1, 14)))
        self.assertEqual(result[-1, 0].item(), sum(range(1, 29)))
        self.assertTrue(all(not layer._forward_hooks for layer in backend.layers))

    def test_audio_only_conversation(self):
        row = {"question": "This transcript must not appear", "audio_path": "/tmp/input.wav"}
        conv = p.conversation(row)
        self.assertEqual(conv[1]["content"], [{"type": "audio", "audio": "/tmp/input.wav"}])
        self.assertNotIn(row["question"], str(conv))

    def test_generation_wiring_all_steps_text_only_and_baseline(self):
        backend = p.Backend.__new__(p.Backend)
        backend.layers = [torch.nn.Identity() for _ in range(28)]
        backend.inputs = lambda row: {"input_ids": torch.tensor([[1, 2, 3]])}
        observed = []

        def generate(**kwargs):
            self.assertFalse(kwargs["return_audio"])
            self.assertFalse(kwargs["thinker_do_sample"])
            self.assertTrue(kwargs["thinker_use_cache"])
            for width in [3, 1, 1]:
                value = torch.zeros(1, width, 2)
                for layer in backend.layers:
                    value = layer(value)
                observed.append(value[0, -1, 0].item())
            return torch.tensor([[1, 2, 3, 4, 5]])

        def decode(ids, **kwargs):
            self.assertEqual(ids.tolist(), [[4, 5]])
            return ["answer"]

        backend.model = SimpleNamespace(generate=generate)
        backend.processor = SimpleNamespace(batch_decode=decode)
        self.assertEqual(backend.generate({}, torch.ones(16, 2), .5, 3), "answer")
        self.assertEqual(observed, [8., 8., 8.])
        observed.clear()
        backend.generate({}, torch.ones(16, 2), 0, 3)
        self.assertEqual(observed, [0., 0., 0.])
        self.assertTrue(all(not layer._forward_hooks for layer in backend.layers))

    def test_pair_alignment_overlap_resume_and_artifacts(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for kind, folder in p.FOLDERS.items():
                for split, names in [("train_100.json", ["a.wav", "b.wav"]),
                                     ("test_250.json", ["c.wav"])]:
                    rows = [{"audio_file": name, "scenario": "test", "question": kind} for name in names]
                    if kind == "safe":
                        rows.reverse()  # Match on id, not JSON row order.
                    p.save(root / folder / split, rows)
                    for name in names:
                        audio = root / folder / "question" / name
                        audio.parent.mkdir(exist_ok=True)
                        audio.touch()
            pairs = p.load_pairs(root, "train")
            self.assertEqual([pair["safe"]["audio_file"] for pair in pairs], ["a.wav", "b.wav"])
            args = SimpleNamespace(data_root=root, limit=0, model="unused", run_dir=root / "run")
            settings = {"hidden_size": 2}
            count = []

            class FakeBackend:
                def __init__(self, model):
                    pass

                def capture(self, row):
                    count.append(row)
                    return torch.full((16, 2), 2. if row["kind"] == "safe" else 5.)

            with patch.object(p, "model_settings", return_value=settings), patch.object(p, "Backend", FakeBackend):
                p.extract(args)
                self.assertEqual(len(count), 4)
                p.extract(args)
                self.assertEqual(len(count), 4)  # Resume never loads/reexecutes the model.
                args.limit = 1
                with self.assertRaisesRegex(ValueError, "configuration changed"):
                    p.extract(args)
            vectors = p.load_tensor(args.run_dir / "vectors.pt")
            torch.testing.assert_close(vectors["directions"], torch.full((16, 2), 3.))
            states = p.load_tensor(args.run_dir / "hidden_states.pt")
            self.assertEqual(states["safe"].shape, (2, 16, 2))
            # Detect split leakage before any model call.
            for folder in p.FOLDERS.values():
                p.save(root / folder / "test_250.json", p.read_json(root / folder / "train_100.json"))
            with self.assertRaisesRegex(ValueError, "overlap"):
                p.dataset(args)

    def test_reject_nonfinite_states(self):
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            p.validate_states(torch.full((16, 2), float("nan")), {"hidden_size": 2})


if __name__ == "__main__":
    unittest.main()
