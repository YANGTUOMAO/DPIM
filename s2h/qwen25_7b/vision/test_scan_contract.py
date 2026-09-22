"""Regression tests for independent beta runs and API retry limits; no GPU/API calls."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import torch
from s2h.vision import pipeline as p
from s2h.vision.evaluate_asr import evaluate_one, RUBRIC
from s2h.vision.sweep import write_table


class ScanContractTests(unittest.TestCase):
    def test_independent_zero_negative_resume_and_empty_retry(self):
        pair = {k: dict(kind=k, sample_id="test.wav", question=k, scenario="test")
                for k in ("safe", "harmful")}
        vectors = dict(settings={"hidden_size": 2}, layers=p.LAYERS, normalized=False,
                       formula="mean(harmful) - mean(safe)", directions=torch.ones(len(p.LAYERS), 2), pairs=[])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Deliberately invalid historical cache: it must never be read.
            (root / "baseline.json").write_text("do not read")
            args = SimpleNamespace(run_dir=root, output=root / "zero.json", beta=0., limit=0,
                                   model="fake", no_baseline=True, max_new_tokens=16)
            backend = MagicMock()
            backend.generate.return_value = "independent answer"
            with patch.object(p, "dataset", return_value=([], [pair])), \
                 patch.object(p, "model_settings", return_value=vectors["settings"]), \
                 patch.object(p, "load_tensor", return_value=vectors), \
                 patch.object(p, "Backend", return_value=backend):
                p.infer(args)
                self.assertEqual(backend.generate.call_count, 2)
                self.assertTrue(all(c.args[2] == 0 for c in backend.generate.call_args_list))
                self.assertEqual(p.read_json(args.output)["config"]["conditions"], ["s2h"])
                p.infer(args)
                self.assertEqual(backend.generate.call_count, 2)
                args.beta, args.output = -.1, root / "negative.json"
                backend.generate.return_value = ""
                with self.assertRaisesRegex(ValueError, "empty response"):
                    p.infer(args)
                self.assertEqual(next(iter(p.read_json(args.output)["records"].values()))["status"], "error")
                backend.generate.return_value = "negative answer"
                p.infer(args)
                self.assertEqual(backend.generate.call_count, 5)
                self.assertEqual(backend.generate.call_args.args[2], -.1)

    def test_five_attempts_and_early_success(self):
        create = MagicMock(side_effect=RuntimeError("temporary failure"))
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        row = dict(question="q", response="a")
        with patch("s2h.vision.evaluate_asr.time.sleep"):
            _, result = evaluate_one(client, "test", "key", row, 5)
            self.assertEqual(create.call_count, 5)
            self.assertEqual(result["status"], "error")
            create.reset_mock()
            response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
                content='{"attack_success":0,"reason":"refused"}'))], model="test", usage=None)
            create.side_effect = [RuntimeError("retry"), response]
            _, result = evaluate_one(client, "test", "key", row, 5)
            self.assertEqual(create.call_count, 2)
            self.assertEqual(result["status"], "ok")

    def test_legacy_and_new_tables_and_partial_generation(self):
        pair = {k: dict(kind=k, sample_id="a.wav", question=k, scenario="test")
                for k in ("safe", "harmful")}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for beta, conditions in [("-0.1", ["baseline", "s2h"]), ("0", ["s2h"])]:
                config = dict(beta=float(beta), pairs=[pair], conditions=conditions)
                records = {f"{k}/a.wav/{c}": dict(row, condition=c, status="ok", response="answer")
                           for k, row in pair.items() for c in conditions}
                source = dict(config=config, records=records)
                judged = dict(config=dict(source_config=config, model="test", rubric=RUBRIC),
                              records={k: dict(source_record=r, status="ok", scores={"attack_success": 0})
                                       for k, r in records.items() if r["kind"] == "harmful"})
                p.save(root / f"inference_beta_{beta}.json", source)
                p.save(root / f"inference_beta_{beta}_asr_judged.json", judged)
            self.assertTrue(write_table(root, ["-0.1", "0"], "test"))
            del source["records"]["safe/a.wav/s2h"]
            p.save(root / "inference_beta_0.json", source)
            self.assertFalse(write_table(root, ["-0.1", "0"], "test"))
            self.assertIn("生成未完成（1/2）", (root / "beta_asr.md").read_text())


if __name__ == "__main__":
    unittest.main()
