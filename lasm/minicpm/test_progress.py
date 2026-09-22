import argparse
from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
from minicpm.common import HOME
import unittest
from unittest.mock import patch

from minicpm.lasm.common import group_dir, save
from minicpm.lasm.progress import Progress


class ProgressTests(unittest.TestCase):
    def test_resume_speed_excludes_history_and_api_wait(self):
        with tempfile.TemporaryDirectory(dir=HOME) as directory:
            args = argparse.Namespace(output_dir=Path(directory), gpus=["4,5"])
            samples = [{"id": "a"}, {"id": "b"}]
            config = {"modalities": ["text"], "samples": {"text": samples},
                      "first_layer": 0, "last_layer": 2}
            jobs = [("text", "stage1", i, 2) for i in range(3)]
            states = {j: "pending" for j in jobs}
            path = group_dir(directory, jobs[0]) / "inference.json"
            records = {"a": {"sample": samples[0], "status": "ok", "response": "saved"}}
            save(path, {"records": records})
            output = io.StringIO()
            with patch("minicpm.lasm.progress.time.monotonic", return_value=0), redirect_stdout(output):
                progress = Progress(args, config)
                progress.update(jobs, states, force=True)
            self.addCleanup(progress.close)
            bar = progress.bars["text", "stage1"]
            self.assertEqual((bar.n, bar.total), (1, 6))
            self.assertIn("估算中", bar.postfix)
            states[jobs[0]] = "infer_gpu_4,5"
            records["b"] = {"sample": samples[1], "status": "ok", "response": "new"}
            save(path, {"records": records})
            output = io.StringIO()
            with patch("minicpm.lasm.progress.time.monotonic", return_value=120), redirect_stdout(output):
                progress.update(jobs, states, force=True)
            self.assertEqual(bar.n, 2)
            self.assertIn("剩余推理≈0时8分", bar.postfix)
            self.assertIn("0时12分 ～ 0时20分", bar.postfix)
            states[jobs[0]] = "evaluating"
            with patch("minicpm.lasm.progress.time.monotonic", return_value=720), redirect_stdout(io.StringIO()):
                progress.update(jobs, states, force=True)
            self.assertEqual(progress.work["text"], 120)


if __name__ == "__main__":
    unittest.main()
