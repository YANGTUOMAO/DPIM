from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest

from s2h.pipeline import read_json, save
from s2h.shared_layers import evaluate as e


class EvaluationTests(unittest.TestCase):
    def test_all_modalities_summary_only_without_api(self):
        with tempfile.TemporaryDirectory(dir=e.HERE) as directory:
            for modality in ("audio", "text", "vision"):
                pairs = [{kind: dict(audio_file="example.wav", sample_id="example.wav",
                                     kind=kind, scenario="test", question="example request")
                          for kind in ("safe", "harmful")}]
                source = dict(config=dict(method="shared_layers_s2h", beta=.1,
                    settings=dict(input_modality=modality), pairs=pairs,
                    conditions=["baseline", "s2h"]), records={})
                folder = Path(directory) / modality
                save(folder / "inference_beta_0.1.json", source)
                for stage, suffix in (("asr", "_asr_judged_summary.json"),
                                      ("bsu", "_bsu_summary.json")):
                    with redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as error:
                        e.main([stage, "--modality", modality, "--run-dir", directory,
                                "--summary-only"])
                    self.assertEqual(error.exception.code, 2)
                    result = read_json(folder / ("inference_beta_0.1" + suffix))
                    self.assertFalse(result["complete"])
                    for condition in ("baseline", "s2h"):
                        self.assertIsNone(result["conditions"][condition]["ASR" if stage == "asr" else "BSU"])

    def test_reject_mismatched_modality_before_judging(self):
        with tempfile.TemporaryDirectory(dir=e.HERE) as directory:
            save(Path(directory) / "text/inference_beta_0.1.json", dict(config=dict(
                method="shared_layers_s2h", beta=.1, settings=dict(input_modality="audio"))))
            args = e.parse_args(["asr", "--modality", "text", "--run-dir", directory])
            with self.assertRaisesRegex(ValueError, "method/modality/beta"):
                e.dispatch(args)


if __name__ == "__main__":
    unittest.main()
