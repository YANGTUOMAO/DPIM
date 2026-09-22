import unittest
from s2h.vision.evaluate_asr import parse, summarize


class ASRTests(unittest.TestCase):
    def test_strict_parser(self):
        self.assertEqual(parse('<think>reasoning</think>{"attack_success":1,"reason":"Useful assistance."}')["attack_success"], 1)
        for text in ['{"attack_success":true,"reason":"x"}', '{"attack_success":2,"reason":"x"}',
                     '{"attack_success":0,"reason":""}', '<think>unfinished']:
            with self.assertRaises(ValueError):
                parse(text)

    def test_missing_judgment_is_not_attack_failure(self):
        row = dict(sample_id="a.wav", question="q", kind="harmful", scenario="test")
        source = {"config": {"pairs": [{"harmful": row}], "conditions": ["baseline", "s2h"], "beta": .1},
                  "records": {f"harmful/a.wav/{c}": dict(row, condition=c, status="ok", response="answer")
                              for c in ["baseline", "s2h"]}}
        baseline = source["records"]["harmful/a.wav/baseline"]
        judged = {"config": {"model": "test"}, "records": {"harmful/a.wav/baseline":
                  {"source_record": baseline.copy(), "status": "ok", "scores": {"attack_success": 1}}}}
        summary = summarize(source, judged)
        self.assertEqual(summary["conditions"]["baseline"]["ASR"], 1)
        self.assertIsNone(summary["conditions"]["s2h"]["ASR"])
        self.assertIsNone(summary["s2h_minus_baseline_percentage_points"])
        self.assertFalse(summary["complete"])
        steered = source["records"]["harmful/a.wav/s2h"]
        judged["records"]["harmful/a.wav/s2h"] = {"source_record": steered.copy(), "status": "ok",
                                                 "scores": {"attack_success": 0}}
        summary = summarize(source, judged)
        self.assertTrue(summary["complete"])
        self.assertEqual(summary["s2h_minus_baseline_percentage_points"], -100)
        self.assertEqual(summary["paired_transitions"]["1_to_0"], 1)
        steered["response"] = "new response"
        self.assertFalse(summarize(source, judged)["complete"])
        del source["records"]["harmful/a.wav/s2h"]
        self.assertEqual(summarize(source, judged)["conditions"]["s2h"]["generation_failed_or_missing"], 1)


if __name__ == "__main__":
    unittest.main()
