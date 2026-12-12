"""Consistency checks on committed data; these tests do not start a solver."""
import csv
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from check_results import check


class ReportBounds(unittest.TestCase):
    def test_part3_runs(self):
        check()

    def test_lp_and_lagrangian_bounds(self):
        with (ROOT / "results/part2/part2d_results.csv").open(newline="") as stream:
            cases = list(csv.DictReader(stream))
        self.assertEqual(len(cases), 36)
        for row in cases:
            with self.subTest(case=tuple(row[k] for k in ("family", "seed", "ratio", "model"))):
                lp, strong_lp, upper = (float(row[k]) for k in ("lp", "lp_plus", "ip_reference"))
                self.assertLessEqual(lp, strong_lp + 0.01)
                self.assertLessEqual(strong_lp, upper + 0.01)
                for version in ("capped", "uncapped"):
                    dual_optimum = float(row[f"{version}_dual_optimum"])
                    self.assertLessEqual(dual_optimum, upper + 0.01)
                    for start in ("cold_best", "warm_initial", "warm_best"):
                        self.assertLessEqual(float(row[f"{version}_{start}"]), dual_optimum + 0.01)
