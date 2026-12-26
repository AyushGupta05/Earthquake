"""Check signs, complete grids, role assignments and protection against partial claims."""
from pathlib import Path
import unittest

import pandas as pd

from experiments.fresh_summary import check_fits, screen, summarize


ROOT = Path(__file__).resolve().parents[1]/"results"/"fresh"


def read(k):
    return pd.read_csv(ROOT/"pilot"/"matched"/("geofon_"+k+".csv"), float_precision="round_trip")


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.inputs = [read(k) for k in ("network", "decisions", "splits", "station")]
        self.n, self.h = check_fits("geofon", "pilot", *self.inputs)

    def test_public_pilot(self):
        table, summary = screen(ROOT, ["geofon"], "pilot")
        self.assertEqual(len(table), 36)
        self.assertEqual(len(summary), 12)
        self.assertEqual(self.n, 31020)
        self.assertEqual(self.h, 562)
        self.assertTrue(table.passed.all())
        self.assertFalse(summary.all_five_pass.any())
        with self.assertRaises(ValueError):
            screen(ROOT, ["geofon", "geofon"], "pilot")

    def test_missing_and_repeated_training(self):
        frame = self.inputs[0].copy()
        for bad in (frame.iloc[1:], pd.concat([frame, frame.iloc[0:1]])):
            with self.assertRaises(ValueError):
                check_fits("geofon", "pilot", bad, *self.inputs[1:])
        self.inputs[2].loc[0, "calfold"] = 0
        with self.assertRaises(ValueError):
            check_fits("geofon", "pilot", *self.inputs)

    def test_mixed_scores(self):
        ledger, pairs = read("ledger"), read("paired")
        altered = ledger.copy()
        altered.loc[altered.method == "P58", "d_free15_tail"] = 0.
        with self.assertRaises(AssertionError):
            list(summarize("geofon", "pilot", altered, pairs, self.n, self.h))
        with self.assertRaises(ValueError):
            list(summarize("geofon", "pilot", ledger, pairs.iloc[1:], self.n, self.h))
        with self.assertRaises(ValueError):
            list(summarize("geofon", "smoke", ledger, pairs, self.n, self.h))
        altered = ledger.copy()
        altered.loc[altered.method == "P58", "point_pass"] = False
        with self.assertRaises(ValueError):
            list(summarize("geofon", "pilot", altered, pairs, self.n, self.h))
