"""Exercise unified routing and summary-only evaluation without GPUs or API calls."""
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from s2h_3b import pipeline as p, evaluate, sweep, beta_sweep


class CLITests(unittest.TestCase):
    def test_modalities_are_explicit_and_output_is_unambiguous(self):
        for args in (["infer"], ["infer", "--modalities", "audio", "text", "--output", "x.json"],
                     ["extract", "--modalities", "text", "--lasm-alpha", "1.1", "--no-baseline"]):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                p.parse_args(args)
        seen = []
        with tempfile.TemporaryDirectory() as tmp, patch.object(p, "run_modality", side_effect=lambda a: seen.append(a)):
            p.main(["preflight", "--modalities", "audio", "text", "vision", "audio", "--run-dir", tmp])
            self.assertEqual([a.modality for a in seen], ["audio", "text", "vision"])
            self.assertEqual([a.run_dir for a in seen], [Path(tmp)/m for m in p.LAYERS])

    def test_all_keeps_extraction_unscaled(self):
        args = p.parse_args(["all", "--modalities", "text", "--lasm-alpha", "1.1", "--no-baseline"])
        args.modality = "text"
        with tempfile.TemporaryDirectory() as tmp:
            args.run_dir = Path(tmp)
            events = []
            with patch.object(p, "dataset", return_value=([], [])), \
                 patch.object(p, "model_settings", return_value={}), \
                 patch.object(p, "extract", side_effect=lambda a: events.append("extract")), \
                 patch.object(p, "infer", side_effect=lambda a: events.append("infer")), redirect_stdout(StringIO()):
                p.run_modality(args)
            self.assertEqual(events, ["extract", "infer"])

    def test_all_evaluation_modalities_continue_on_incomplete(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            root = Path(tmp)
            for modality, layers in p.LAYERS.items():
                pair = {kind: dict(sample_id="a", kind=kind, question="q", scenario="test")
                        for kind in ("safe", "harmful")}
                source = dict(config=dict(settings=dict(input_modality=modality, layers=layers, hidden_size=2048),
                                         pairs=[pair], conditions=["lasm_s2h"], method="lasm+s2h", alpha=1.1,
                                         beta=.1), records={})
                p.save(root/modality/p.inference_filename(1.1, .1), source)
            for stage in ("asr", "bsu"):
                with self.assertRaises(SystemExit) as error:
                    evaluate.main([stage, "--modalities", *p.LAYERS, "--run-dir", str(root),
                                   "--lasm-alpha", "1.1", "--summary-only"])
                self.assertEqual(error.exception.code, 2)
                for modality in p.LAYERS:
                    stem = p.inference_filename(1.1, .1)[:-5]
                    suffix = "_asr_judged_summary.json" if stage == "asr" else "_bsu_summary.json"
                    summary = p.read_json(root/modality/(stem+suffix))
                    self.assertFalse(summary["complete"])
                    self.assertIsNone(summary["conditions"]["lasm_s2h"]["ASR" if stage == "asr" else "BSU"])

    def test_evaluation_rejects_wrong_modality(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)/"inference.json"
            p.save(source, dict(config=dict(settings=dict(input_modality="audio", layers=p.LAYERS["audio"],
                                                           hidden_size=2048)), records={}))
            with self.assertRaisesRegex(ValueError, "modality/layers"):
                evaluate.main(["bsu", "--modalities", "text", "--input", str(source), "--summary-only"])

    def test_sweep_cli_from_outside_project_has_no_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            command = ["bash", str(p.HERE/"run.sh"), "sweep", "--modalities", "audio", "text", "vision",
                       "--alpha-range", "1", "1", "1", "--beta-range", "0", "0", "1", "--dry-run"]
            result = subprocess.run(command, cwd=tmp, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            jobs = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
            self.assertEqual(len(jobs), 3)
            for job in jobs:
                infer, bsu = job["commands"]
                p.parse_args(infer[3:])
                evaluate.parse_args(bsu[2:])
                self.assertIn(p.MODEL, infer)
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_beta_scan_all_modalities_routes_and_does_not_write(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            with patch.object(beta_sweep.subprocess, "run", side_effect=AssertionError("dry run launched a process")):
                beta_sweep.main(["--modalities", *p.LAYERS, "--beta-range", "0", "0", "1",
                                 "--output-dir", tmp, "--dry-run"])
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_summary_only_shell_needs_no_credentials_or_bashrc(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rc = root / "bashrc"
            rc.write_text("exit 99\n")
            pair = {kind: dict(sample_id="a", kind=kind, question="q", scenario="test")
                    for kind in ("safe", "harmful")}
            source = dict(config=dict(settings=dict(input_modality="text", layers=p.LAYERS["text"],
                                                     hidden_size=2048), pairs=[pair],
                                      conditions=["s2h"], beta=.1), records={})
            p.save(root/"text"/p.inference_filename(None, .1), source)
            env = dict(os.environ, BASHRC=str(rc), OPENAI_BASE_URL="", YUNWU_API_KEY="")
            result = subprocess.run(["bash", str(p.HERE/"run.sh"), "bsu", "--modalities", "text",
                                     "--run-dir", str(root), "--summary-only"],
                                    env=env, cwd=tmp, text=True, capture_output=True)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertTrue((root/"text/inference_beta_0.1_bsu_summary.json").is_file())


if __name__ == "__main__":
    unittest.main()
