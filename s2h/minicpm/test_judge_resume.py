"""Judge switching retains successes and retries only pending calls, without APIs."""
import copy
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from minicpm.common import HOME
from minicpm.s2h import asr, bsu, sweep


class JudgeResumeTests(unittest.TestCase):
    def test_switch_reuses_success_and_retries_failure_and_missing(self):
        with tempfile.TemporaryDirectory(dir=HOME) as directory:
            root = Path(directory)
            pairs = {kind: dict(sample_id=kind, question="q", kind=kind, scenario="test")
                     for kind in ("harmful", "safe")}
            source = dict(config=dict(pairs=[pairs], conditions=["lasm_s2h"]), records={})
            for kind, row in pairs.items():
                source["records"][f"{kind}/{kind}/lasm_s2h"] = dict(
                    row, condition="lasm_s2h", response="answer", status="ok")
            harmful = source["records"]["harmful/harmful/lasm_s2h"]
            kept = dict(status="ok", source_record=harmful, scores=dict(normality=1), returned_model="old")
            cache = dict(config=dict(source_config=source["config"], model="old",
                                     normality_rubric=bsu.NORMALITY_RUBRIC, task_rubric=bsu.TASK_RUBRIC),
                         records={"normality/harmful/harmful/lasm_s2h": kept,
                                  "normality/safe/safe/lasm_s2h": dict(status="error")})
            path = root / "bsu.json"
            asr_cache = dict(records={"harmful/harmful/lasm_s2h": dict(
                status="ok", source_record=harmful, scores=dict(attack_success=0), returned_model="old")})
            args = SimpleNamespace(bsu_output=str(path), input=str(root / "inference.json"), model="new",
                                   summary_only=False, workers=1, retries=1, lambda_weight=2)
            calls = []

            def judge(client, model, key, row, retries, *, rubric, score_field):
                calls.append((model, key))
                return key, dict(status="ok", source_record=row, scores={score_field: 1}, returned_model=model)

            for legacy in (True, False):
                with self.subTest(legacy=legacy):
                    calls.clear()
                    if not legacy:
                        cache["config"]["attack_rubric"] = asr.RUBRIC
                    bsu.save(path, cache)
                    with patch.dict(os.environ, OPENAI_BASE_URL="https://example.invalid", YUNWU_API_KEY="test"), \
                            patch.dict("sys.modules", openai=SimpleNamespace(OpenAI=MagicMock(), DefaultHttpxClient=MagicMock())), \
                            patch.object(asr, "evaluate_one", side_effect=judge):
                        result = bsu.evaluate(args, source, asr_cache, root / "asr.json")
                    self.assertTrue(result["complete"])
                    self.assertEqual(set(calls), {("new", "normality/safe/safe/lasm_s2h"),
                                                  ("new", "task_success/safe/safe/lasm_s2h")})
                    saved = bsu.read_json(path)
                    self.assertEqual(saved["records"]["normality/harmful/harmful/lasm_s2h"], kept)
                    self.assertEqual(saved["config"]["model"], "new")
            bad = copy.deepcopy(cache)
            bad["config"]["task_rubric"] = "changed"
            bsu.save(path, bad)
            with self.assertRaisesRegex(ValueError, "configuration changed"):
                bsu.evaluate(args, source, asr_cache, root / "asr.json")

    def test_sweep_manifest_and_old_summary_accept_new_judge(self):
        with tempfile.TemporaryDirectory(dir=HOME / "s2h") as directory:
            root = Path(directory)
            argv = ["--modalities", "text", "--alpha-range", "1", "1", "1",
                    "--beta-range", "0", "0", "1", "--phase", "bsu", "--output-dir", str(root)]
            with patch("minicpm.s2h.pipeline.model_settings", return_value={}), \
                    patch.object(sweep, "schedule", return_value=True) as schedule:
                sweep.main(argv + ["--judge-model", "old"])
                sweep.main(argv + ["--judge-model", "new"])
                self.assertEqual(schedule.call_count, 2)
                with self.assertRaises(SystemExit):
                    sweep.main(argv + ["--judge-model", "new", "--max-new-tokens", "123"])
            self.assertEqual(sweep.read(root / "sweep.json")["judge_model"], "new")
            job = ("text", "1", "0")
            folder, _, summary = sweep.job_paths(root, job)
            folder.mkdir(parents=True)
            sweep.save(summary, dict(alpha=1, beta=0, judge_model="old", **{"lambda": 2},
                                     conditions={"lasm_s2h": dict(MSNR=1, NSNAR=1, BSU=1, complete=True,
                                                                 harmful=dict(judged=1, expected=1),
                                                                 safe=dict(judged=1, expected=1))}))
            self.assertTrue(sweep.report(SimpleNamespace(output_dir=root, judge_model="new", bsu_lambda=2),
                                         [job], {job: "saved"}))
