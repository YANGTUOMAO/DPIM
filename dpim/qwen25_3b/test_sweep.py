"""CPU-only scheduling tests: no models, GPUs or API calls."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("alpha_beta_sweep", Path(__file__).with_name("sweep.py"))
sweep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sweep)


class SweepTests(unittest.TestCase):
    def test_switch_judge_in_existing_sweep_and_read_old_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            argv = ["--modalities", "text", "--alpha-range", "1", "1", "1",
                    "--beta-range", "0", "0", "1", "--phase", "table",
                    "--output-dir", str(root), "--judge-model", "old"]
            with patch.object(sweep, "HERE", root), patch.object(sweep, "report", return_value=True):
                sweep.main(argv)
                sweep.main(argv[:-1] + ["new"])
                self.assertEqual(sweep.read(root / "train" / "sweep.json")["judge_model"], "new")
                with self.assertRaises(SystemExit):
                    sweep.main(argv[:-1] + ["new", "--model", "/different-model"])
            args = SimpleNamespace(output_dir=root, judge_model="new", bsu_lambda=2)
            job = ("text", "1", "0")
            folder, _, summary = sweep.job_paths(root, job)
            folder.mkdir(parents=True)
            metric = dict(MSNR=1, NSNAR=1, BSU=1, complete=True,
                          harmful=dict(judged=1, expected=1), safe=dict(judged=1, expected=1))
            sweep.save(summary, dict(alpha=1, beta=0, judge_model="old", **{"lambda": 2},
                                     conditions={"lasm_s2h": metric}))
            self.assertTrue(sweep.report(args, [job], {job: "saved"}))

    def test_decimal_ranges(self):
        self.assertEqual(sweep.values("-0.1", "0.2", "0.1"), ["-0.1", "0", "0.1", "0.2"])
        self.assertEqual(sweep.values("1.10", "1.10", "0.05"), ["1.1"])
        for values in [("0", "1", "0.3"), ("0", "1", "0"), ("nan", "1", "1")]:
            with self.assertRaises(ValueError):
                sweep.values(*values)
        self.assertEqual(sweep.gpu_slots("0,0,1"), ["0", "0", "1"])

    def test_inference_continues_during_bsu_and_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(output_dir=Path(directory), phase="all", gpus=["0", "0", "1"], bsu_jobs=1,
                                   infer_attempts=1, infer_retry_delay=0)
            jobs = [("audio", "1", str(i)) for i in range(7)]
            events, processes = [], []

            class Process:
                def __init__(self, job, phase, gpu):
                    self.job, self.phase, self.gpu = job, phase, gpu
                    self.done = False
                    self.ticks = 0

                def poll(self):
                    if not self.done:
                        self.ticks += 1
                        # Finish first inference immediately; BSU needs many polls.
                        self.done = self.ticks >= (10 if self.phase == "bsu" else 2)
                    return (1 if self.job == jobs[1] and self.phase == "infer" else 0) if self.done else None

            def launch(args, job, phase, gpu):
                active = [p for p in processes if not p.done]
                if phase == "infer":
                    self.assertLess(sum(p.phase == "infer" and p.gpu == gpu for p in active), args.gpus.count(gpu))
                    folder, source, _ = sweep.job_paths(args.output_dir, job)
                    folder.mkdir(parents=True)
                    source.write_text("{}")
                else:
                    self.assertLess(sum(p.phase == "bsu" for p in active), args.bsu_jobs)
                events.append((job, phase, gpu, any(p.phase == "bsu" for p in active)))
                process = Process(job, phase, gpu)
                processes.append(process)
                return process

            snapshots = []
            def report(args, jobs, states):
                snapshots.append(dict(states))
                return all(s == "complete" for s in states.values())

            with patch.object(sweep.time, "sleep"):
                self.assertFalse(sweep.schedule(args, jobs, launch, report))
            self.assertEqual([e[2] for e in events[:3]], ["0", "0", "1"])
            self.assertTrue(any(phase == "infer" and overlapping for _, phase, _, overlapping in events))
            self.assertFalse(any(job == jobs[1] and phase == "bsu" for job, phase, _, _ in events))
            self.assertEqual(snapshots[-1][jobs[1]], "infer_failed")
            self.assertEqual(sum(s == "complete" for s in snapshots[-1].values()), 6)

    def test_delayed_retry_migrates_and_preserves_progress(self):
        # Exercise both a model process failure and a process launch failure.
        for launch_error in (False, True):
            with self.subTest(launch_error=launch_error), tempfile.TemporaryDirectory() as directory:
                args = SimpleNamespace(output_dir=Path(directory), phase="all", gpus=["0", "1"],
                                       bsu_jobs=1, infer_attempts=3, infer_retry_delay=2)
                jobs = [("audio", "1", str(i)) for i in range(3)]
                now, calls, events, snapshots = [0.0], {}, [], []

                class Process:
                    def __init__(self, code, duration):
                        self.code, self.end = code, now[0] + duration

                    def poll(self):
                        return self.code if now[0] >= self.end else None

                def launch(args, job, phase, gpu):
                    events.append((job, phase, gpu, now[0]))
                    if phase == "bsu":
                        return Process(0, 0)
                    calls[job] = calls.get(job, 0) + 1
                    folder, source, _ = sweep.job_paths(args.output_dir, job)
                    folder.mkdir(parents=True, exist_ok=True)
                    if job == jobs[0] and calls[job] == 1:
                        source.write_text("saved partial progress")
                        if launch_error:
                            raise OSError("temporary process launch failure")
                        return Process(1, 0)
                    if job == jobs[0]:
                        self.assertEqual(source.read_text(), "saved partial progress")
                    else:
                        source.write_text("{}")
                    return Process(0, 0.4)

                def report(args, jobs, states):
                    snapshots.append(dict(states))
                    return all(s == "complete" for s in states.values())

                def sleep(seconds):
                    now[0] += seconds
                    self.assertLess(now[0], 10, "scheduler stuck")

                with patch.object(sweep.time, "monotonic", side_effect=lambda: now[0]), \
                        patch.object(sweep.time, "sleep", side_effect=sleep):
                    self.assertTrue(sweep.schedule(args, jobs, launch, report))
                retries = [e for e in events if e[0] == jobs[0] and e[1] == "infer"]
                self.assertEqual([e[2] for e in retries], ["0", "1"])
                self.assertGreaterEqual(retries[1][3], 2)
                self.assertTrue(any(e[0] == jobs[2] and e[1] == "infer" and e[3] < 2 for e in events))
                self.assertEqual(sum(e[0] == jobs[0] and e[1] == "bsu" for e in events), 1)
                self.assertTrue(any(s[jobs[0]] == "infer_retry_wait_1" for s in snapshots))

    def test_retry_exhaustion_with_only_one_gpu(self):
        args = SimpleNamespace(phase="infer", gpus=["0"], infer_attempts=3,
                               infer_retry_delay=1, bsu_jobs=1)
        jobs = [("audio", "1", "0")]
        now, events, final = [0.0], [], {}

        class FailedProcess:
            def poll(self):
                return 1

        def launch(args, job, phase, gpu):
            events.append(now[0])
            return FailedProcess()

        def report(args, jobs, states):
            final.update(states)
            return False

        def sleep(seconds):
            now[0] += seconds
            self.assertLess(now[0], 10, "scheduler stuck")

        with patch.object(sweep.time, "monotonic", side_effect=lambda: now[0]), \
                patch.object(sweep.time, "sleep", side_effect=sleep):
            self.assertFalse(sweep.schedule(args, jobs, launch, report))
        self.assertEqual(len(events), 3)
        self.assertGreaterEqual(events[1] - events[0], 1)
        self.assertGreaterEqual(events[2] - events[1], 1)
        self.assertEqual(final[jobs[0]], "infer_failed")

    def test_commands_all_modalities_and_precision(self):
        args = SimpleNamespace(output_dir=Path("/tmp/test"), model="/model", data_root="/data",
                               run_dir="/vectors", limit=0,
                               max_new_tokens=256, image_dir="/images", judge_model="judge",
                               bsu_lambda=2, judge_workers=8, retries=5, summary_only=False)
        for modality in sweep.MODALITIES:
            infer, bsu = sweep.commands(args, (modality, "1.0000001", "-0.05"))
            self.assertEqual(infer[2], "s2h_3b.pipeline")
            self.assertEqual(infer[infer.index("--modalities") + 1], modality)
            self.assertEqual(infer[infer.index("--run-dir") + 1], "/vectors")
            self.assertEqual(infer[infer.index("--split") + 1], "train")
            self.assertIn("--no-baseline", infer)
            self.assertIn("1.0000001", infer)
            self.assertEqual("--image-dir" in infer, modality == "vision")
            self.assertIn("--summary-output", bsu)
        args.summary_only = True
        _, bsu = sweep.commands(args, ("audio", "1", "0"))
        self.assertEqual(bsu[1:3], ["-m", "s2h_3b.evaluate"])
        self.assertIn("--summary-only", bsu)

    def test_incomplete_bsu_is_not_zero(self):
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(output_dir=Path(directory), judge_model="judge", bsu_lambda=2)
            job = ("text", "1.1", "0.1")
            folder, _, summary = sweep.job_paths(args.output_dir, job)
            folder.mkdir(parents=True)
            metric = dict(MSNR=None, NSNAR=0.5, BSU=None, complete=False,
                          harmful=dict(judged=1, expected=2), safe=dict(judged=2, expected=2))
            sweep.save(summary, dict(alpha=1.1, beta=0.1, judge_model="judge", **{"lambda": 2},
                                     conditions={"lasm_s2h": metric}))
            self.assertFalse(sweep.report(args, [job], {job: "saved"}))
            row = sweep.read(args.output_dir / "results.json")[0]
            self.assertIsNone(row["BSU"])
            self.assertEqual(row["status"], "bsu_failed")
            self.assertEqual(row["harmful_judged"], 1)


if __name__ == "__main__":
    unittest.main()
