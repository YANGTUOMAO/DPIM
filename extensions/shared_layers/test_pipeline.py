import copy
from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch
from s2h.shared_layers import pipeline as p


class SharedTests(unittest.TestCase):
    def sources(self):
        result = {}
        for modality, layers, offset in [("audio", [3, 1, 2], 0),
                                         ("text", [2, 3, 4], 3),
                                         ("vision", [5, 3, 2], 9)]:
            result[modality] = dict(
                settings=dict(input_modality=modality, layers=layers, hidden_size=2, model="same"),
                layers=layers, directions=torch.tensor([[l+offset, -l-offset] for l in layers]),
                normalized=False, formula="mean(harmful) - mean(safe)",
                pairs=[dict(safe=dict(audio_file="train"))])
        return result

    def test_mean_aligns_actual_layer_ids_without_normalization(self):
        result = p.average_vectors(self.sources())
        self.assertEqual(result["layers"], [2, 3])
        torch.testing.assert_close(result["directions"], torch.tensor([[6., -6.], [7., -7.]]))

    def test_reject_incompatible_sources(self):
        for change in (lambda v: v["audio"].update(normalized=True),
                       lambda v: v["text"]["settings"].update(model="different"),
                       lambda v: v["vision"].update(directions=torch.full((3, 2), float("nan")))):
            values = self.sources()
            change(values)
            with self.assertRaises(ValueError):
                p.average_vectors(values)

    def test_shared_hooks_all_steps_and_cleanup(self):
        layers = [torch.nn.Identity() for _ in range(28)]
        vectors = dict(layers=list(range(12, 19)), directions=torch.ones(7, 2))
        observations = []
        def generate(row, directions, beta, tokens):
            self.assertIsNone(directions)
            self.assertEqual(beta, 0)
            for length in [4, 1, 1]:
                values = [layer(torch.zeros(1, length, 2)) for layer in layers]
                observations.append([x[0, -1, 0].item() for x in values])
                self.assertTrue(all(x[:, :-1].count_nonzero() == 0 for x in values))
            if row.get("fail"):
                raise RuntimeError("failed")
            return "answer"
        backend = SimpleNamespace(layers=layers, generate=generate)
        for beta in [.5, -.5, 0]:
            observations.clear()
            p.generate(backend, {}, vectors, beta, 10)
            self.assertEqual(observations, [[beta if 12 <= l <= 18 else 0 for l in range(28)]] * 3)
        with self.assertRaises(RuntimeError):
            p.generate(backend, dict(fail=True), vectors, .5, 10)
        self.assertTrue(all(not l._forward_hooks for l in layers))

    def test_resume_failed_record_and_config_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(run_dir=Path(tmp), no_baseline=False, beta=.1,
                                   max_new_tokens=10, model="same")
            calls = []
            fail = [True]
            def generate(row, directions, beta, tokens):
                calls.append(row["kind"])
                if row["kind"] == "harmful" and fail[0]:
                    raise RuntimeError("retry me")
                return "answer"
            backend = SimpleNamespace(layers=[torch.nn.Identity()], generate=generate)
            impl = SimpleNamespace(Backend=lambda model: backend)
            pairs = [{k: dict(audio_file="test", kind=k) for k in ("safe", "harmful")}]
            vectors = dict(layers=[0], directions=torch.ones(1, 2))
            prepared = (impl, {}, pairs)
            with redirect_stdout(io.StringIO()):
                with self.assertRaises(RuntimeError):
                    p.infer(args, vectors, prepared)
                saved = p.read_json(Path(tmp) / "inference_beta_0.1.json")
                self.assertEqual(saved["records"]["harmful/test/baseline"]["status"], "error")
                fail[0] = False
                p.infer(args, vectors, prepared)
                self.assertEqual(calls.count("safe"), 2)
                self.assertEqual(calls.count("harmful"), 3)
                p.infer(args, vectors, prepared)
                self.assertEqual(len(calls), 5)
                args.max_new_tokens = 20
                with self.assertRaises(ValueError):
                    p.infer(args, vectors, prepared)


if __name__ == "__main__":
    unittest.main()
