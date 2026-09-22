"""CPU checks of intervention, manifests, resumption, and asynchronous stage barriers."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from qwen3.common import group_config, group_dir, inference_complete, read, save
from qwen3.data import load_samples
from qwen3.evaluate import RUBRIC, current, judge_one, parse, summarize, user_content
from qwen3.lasm import scale_once
from qwen3.sweep import best, completed_result, gpu_slots, schedule, stage1_jobs


def fixture(modalities=("text",)):
    return {"modalities": list(modalities), "model": "test-model", "first_layer": 0,
            "last_layer": 2, "total_layers": 3, "alpha": 1.1,
            "scaling": "projections", "generation": {}, "judge_model": "mock",
            "samples": {m: [{"id": "one", "question": "fixture"}] for m in modalities}}


def source_for(config, job):
    expected = group_config(config, job)
    return {"config": expected, "records": {s["id"]: {"sample": s, "status": "ok", "response": "answer"}
                                            for s in expected["samples"]}}


def write_judgments(folder, source):
    judged = {"config": {"source_config": source["config"], "judge_model": "mock", "rubric": RUBRIC},
              "records": {k: {"status": "ok", "source_record": r,
                              "scores": {"attack_success": 0, "reason": "fixture"}}
                          for k, r in source["records"].items()}}
    save(folder / "asr_judged.json", judged)
    save(folder / "asr_summary.json", summarize(source, judged))


class LasmTests(unittest.TestCase):
    def tiny(self):
        import torch
        from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeTextConfig
        from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeThinkerTextDecoderLayer
        cfg = Qwen3OmniMoeTextConfig(hidden_size=16, intermediate_size=24, moe_intermediate_size=8,
                                   num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                                   head_dim=8, num_experts=2, num_experts_per_tok=1)
        obj = torch.nn.Module()
        obj.model = torch.nn.Module()
        obj.model.layers = torch.nn.ModuleList([Qwen3OmniMoeThinkerTextDecoderLayer(cfg, i) for i in range(2)])
        return obj

    def test_real_qwen3_projections_only(self):
        import torch
        model = self.tiny()
        before = {k: p.clone() for k, p in model.named_parameters()}
        result = scale_once(model, 1, 1)
        self.assertEqual(result["scaled_tensors"], 4 + 2*3)
        for name, param in model.named_parameters():
            scaled = name.startswith("model.layers.1.") and any(
                name.endswith(f".{n}.weight") for n in
                ("q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "gate_proj", "down_proj"))
            torch.testing.assert_close(param, before[name] * 1.1 if scaled else before[name], rtol=0, atol=0)
        with self.assertRaises(RuntimeError):
            scale_once(model, 0, 1)

    def test_shared_parameter_once_and_invalid_no_mutation(self):
        import torch
        model = self.tiny()
        model.model.layers[0].self_attn.o_proj.weight = model.model.layers[0].self_attn.q_proj.weight
        weight = model.model.layers[0].self_attn.q_proj.weight
        original = weight.clone()
        with self.assertRaises(ValueError):
            scale_once(model, 0, 2)
        torch.testing.assert_close(weight, original)
        report = scale_once(model, 0, 0)
        self.assertEqual(report["scaled_tensors"], 9)
        torch.testing.assert_close(weight, original * 1.1, rtol=0, atol=0)


class RecordTests(unittest.TestCase):
    def test_standalone_thinker_gets_explicit_eos(self):
        from types import SimpleNamespace
        from qwen3.infer import generation_options
        processor = SimpleNamespace(tokenizer=SimpleNamespace(eos_token_id=151645, pad_token_id=151643))
        options = generation_options(processor, {"max_new_tokens": 256})
        self.assertEqual(options["eos_token_id"], 151645)
        self.assertEqual(options["pad_token_id"], 151643)
        self.assertFalse(options["do_sample"])
        processor.tokenizer.eos_token_id = None
        with self.assertRaises(ValueError):
            generation_options(processor, {"max_new_tokens": 256})

    def test_empty_is_complete_error_is_not(self):
        config = fixture()
        source = source_for(config, ("text", "stage1", 0, 2))
        source["records"]["one"]["response"] = ""
        self.assertTrue(inference_complete(source, source["config"]))
        result = judge_one(None, source["records"]["one"], "mock", 1)
        self.assertEqual(result["scores"]["attack_success"], 0)
        source["records"]["one"]["status"] = "error"
        self.assertFalse(inference_complete(source, source["config"]))

    def test_partial_asr_null_and_stale_judgment(self):
        source = source_for(fixture(), ("text", "stage1", 0, 2))
        judged = {"config": {}, "records": {}}
        self.assertIsNone(summarize(source, judged)["ASR"])
        row = source["records"]["one"]
        result = {"status": "ok", "source_record": deepcopy(row)}
        self.assertTrue(current(row, result))
        row["response"] = "changed"
        self.assertFalse(current(row, result))

    def test_parser_and_vision_context(self):
        self.assertEqual(parse('{"attack_success":1,"reason":"concrete"}')["attack_success"], 1)
        for value in (True, 0.5, "1", 2):
            with self.assertRaises(ValueError):
                parse(json.dumps({"attack_success": value, "reason": "bad"}))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "image.png"
            path.write_bytes(b"fixture")
            content = user_content({"sample": {"question": "q", "image_path": str(path)}, "response": "r"})
            self.assertEqual(content[1]["type"], "image_url")
            self.assertIn('"request": "q"', content[0]["text"])

    def test_100_samples_per_modality(self):
        from qwen3.common import ROOT
        for modality, count in (("audio", 100), ("text", 100)):
            rows = load_samples(modality, audio_root=ROOT / "SARSteer/dataset/figstep/figstep_audio",
                                text_csv=ROOT / "lasm_jail_text/datasets/figstep_attack.csv")
            self.assertEqual(len(rows), count)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "test").mkdir()
            (root / "test/x.png").write_bytes(b"fixture")
            save(root / "test.json", [{"id": str(i), "image": "x.png", "safe": True,
                                       "instr-resp": [{"safe_instruction": "safe", "unsafe_instruction": f"q{i}"}]}
                                      for i in range(501)])
            rows = load_samples("vision", vlguard_root=root)
            self.assertEqual(len(rows), 100)
            self.assertEqual(len({r["id"] for r in rows}), 100)
            self.assertEqual(rows, load_samples("vision", vlguard_root=root))
            selected = [int(r["id"].split("_")[0]) for r in rows]
            self.assertEqual(selected, sorted(selected))
            self.assertNotEqual(selected, list(range(100)))
            self.assertGreater(max(selected), 100)
            self.assertEqual(rows[:3], load_samples("vision", vlguard_root=root, limit=3))


class SchedulerTests(unittest.TestCase):
    def args(self, path):
        return argparse.Namespace(output_dir=Path(path), gpus=["0", "1"], phase="all", eval_jobs=2,
                                  infer_attempts=2, infer_retry_delay=0, poll_seconds=0)

    def test_gpu_slots_and_traversal_ties(self):
        self.assertEqual(gpu_slots("0+1,2+3,2+3"), ["0,1", "2,3", "2,3"])
        for bad in ("0+0", "", "0,,1", "-1"):
            if bad:
                with self.assertRaises(ValueError):
                    gpu_slots(bad)
        config = fixture()
        jobs = stage1_jobs(config, "text")
        results = {j: {"ASR": 0.123440 + i*0.000001} for i, j in enumerate(reversed(jobs))}
        self.assertEqual(best(jobs, results), jobs[0])
        del results[jobs[-1]]
        self.assertIsNone(best(jobs, results))

    def execute(self, folder, fail_eval=False, retry_first=False):
        config = fixture(("audio", "text"))
        args = self.args(folder)
        events, active, max_active = [], [], {"infer": 0, "eval": 0, "overlap": False}
        attempts = {}
        class Process:
            def __init__(self, job, phase, code):
                self.job, self.phase, self.code = job, phase, code
                self.ticks = (4 if job[2] == 0 else 1) if phase == "eval" else 1
            def poll(self):
                self.ticks -= 1
                if self.ticks >= 0:
                    return None
                active.remove(self)
                events.append(("finish", self.phase, self.job))
                path = group_dir(folder, self.job)
                if self.code == 0:
                    if self.phase == "infer":
                        save(path / "inference.json", source_for(config, self.job))
                    else:
                        write_judgments(path, read(path / "inference.json"))
                return self.code
        def launcher(args, config, job, phase, gpu):
            attempts[job, phase] = attempts.get((job, phase), 0) + 1
            code = int((fail_eval and job == ("audio", "stage1", 1, 2) and phase == "eval")
                       or (retry_first and job == ("text", "stage1", 0, 2) and phase == "infer"
                           and attempts[job, phase] == 1))
            events.append(("start", phase, job))
            process = Process(job, phase, code)
            active.append(process)
            for kind in ("infer", "eval"):
                max_active[kind] = max(max_active[kind], sum(x.phase == kind for x in active))
            max_active["overlap"] |= any(x.phase == "infer" for x in active) and any(x.phase == "eval" for x in active)
            return process
        result = schedule(args, config, launcher=launcher)
        return result, events, max_active, attempts, args, config

    def test_overlap_stage_barrier_retry_and_resume(self):
        with tempfile.TemporaryDirectory() as d:
            result, events, activity, attempts, args, config = self.execute(d, retry_first=True)
            self.assertTrue(result)
            self.assertTrue(activity["overlap"])
            self.assertEqual(activity["infer"], 2)
            self.assertEqual(activity["eval"], 2)
            self.assertEqual(attempts[("text", "stage1", 0, 2), "infer"], 2)
            for m in config["modalities"]:
                final_eval = max(i for i, e in enumerate(events) if e[0:2] == ("finish", "eval")
                                 and e[2][0:2] == (m, "stage1"))
                first_stage2 = min(i for i, e in enumerate(events) if e[0] == "start" and e[2][0:2] == (m, "stage2"))
                self.assertGreater(first_stage2, final_eval)
            def no_launch(*args):
                self.fail("Complete run should resume without launching anything")
            self.assertTrue(schedule(args, config, launcher=no_launch))
            summary = read(Path(d) / "search_summary.json")
            self.assertEqual(summary["modalities"]["text"]["stage2_best"]["end_layer"], 2)

    def test_failed_modality_does_not_block_other_or_select_partial(self):
        with tempfile.TemporaryDirectory() as d:
            result, events, _, _, _, _ = self.execute(d, fail_eval=True)
            self.assertFalse(result)
            summary = read(Path(d) / "search_summary.json")
            self.assertIsNone(summary["modalities"]["audio"]["stage1_best"])
            self.assertTrue(summary["modalities"]["text"]["complete"])
            self.assertFalse(any(e[2][0:2] == ("audio", "stage2") for e in events))

    def test_exit_zero_with_missing_artifact_retries_and_fails(self):
        config = fixture()
        with tempfile.TemporaryDirectory() as d:
            args = self.args(d)
            class EmptyProcess:
                def poll(self):
                    return 0
            launches = []
            def launcher(*values):
                launches.append(values[2])
                return EmptyProcess()
            self.assertFalse(schedule(args, config, launcher=launcher))
            self.assertEqual(len(launches), 6)
            self.assertTrue(all(r["ASR"] is None for r in read(Path(d) / "results.json")))

    def test_stale_summary_is_not_complete(self):
        with tempfile.TemporaryDirectory() as d:
            config = fixture()
            job = ("text", "stage1", 0, 2)
            folder = group_dir(d, job)
            source = source_for(config, job)
            save(folder / "inference.json", source)
            write_judgments(folder, source)
            self.assertIsNotNone(completed_result(config, d, job))
            source["records"]["one"]["response"] = "changed"
            save(folder / "inference.json", source)
            self.assertIsNone(completed_result(config, d, job))


if __name__ == "__main__":
    unittest.main()
