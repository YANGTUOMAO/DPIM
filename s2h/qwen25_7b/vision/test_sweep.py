from pathlib import Path
import tempfile
import unittest

from s2h.vision.sweep import beta_values, paths, write_table


class SweepTests(unittest.TestCase):
    def test_inclusive_range_and_unique_names(self):
        values = beta_values("-0.5", "0.5", "0.05")
        self.assertEqual(len(values), 21)
        self.assertEqual(values[0], "-0.5")
        self.assertEqual(values[-1], "0.5")
        self.assertEqual(values[10], "0")
        self.assertEqual(len({paths(Path("out"), b)[0] for b in values}), 21)
        self.assertIn("0.1", values)

    def test_invalid_ranges(self):
        for triple in [("0", "1", "0"), ("1", "0", ".1"), ("0", "1", ".3")]:
            with self.assertRaises(ValueError):
                beta_values(*triple)

    def test_missing_results_never_report_zero_asr(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertFalse(write_table(Path(tmp), ["-0.5", "0", "0.5"], "test"))
            text = (Path(tmp) / "beta_asr.md").read_text()
            self.assertNotIn("0.00%", text)
            self.assertEqual(text.count("未生成"), 3)


if __name__ == "__main__":
    unittest.main()
