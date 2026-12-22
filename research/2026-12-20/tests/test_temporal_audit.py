import unittest
from itertools import product

import numpy as np
import pandas as pd

from experiments.temporal_audit import SECONDS, FOLDS, verify, summarize


class MatchedTrainingTests(unittest.TestCase):
    def setUp(self):
        self.sizes = {0: [24, 9, 5], 4: [15, 6, 3], 5: [8, 3, 1]}

    def source(self, fold=0):
        data = []
        for seconds, t in product(SECONDS, (4, 5)):
            d = .12 if fold == 3 else -.05 if fold < 3 else 0.
            x = dict(region="nc", fold=fold, population="all", method="P58",
                     reference="mix", threshold=t, seconds=seconds, point_pass=d <= 0.,
                     event_pass=t == 5)
            for s, cut, delta in [("all", 0, d), ("high", t, -.1)]:
                x[s+"_n"], x[s+"_events"], x[s+"_clusters"] = self.sizes[cut]
                x[s+"_ref_mae"] = .5
                x[s+"_mae"] = .5+delta
                x[s+"_d"] = delta
                x[s+"_event_d"] = -.05 if t == 5 else 0.
            data.append(x)
        return pd.DataFrame(data)

    def read(self, data, fold=0):
        return verify(data, fold, "nc", ["P58"], ["mix"], self.sizes).assign(period="forward")

    def panel(self):
        return pd.concat([self.read(self.source(k), k) for k in FOLDS], ignore_index=True)

    def test_one_target_five_fits(self):
        table = summarize(self.panel())
        self.assertEqual(len(table), 6)
        self.assertTrue(table.both_wins.eq(4).all())
        self.assertTrue(table.high_wins.eq(5).all())
        self.assertTrue(table.mean_win.all())
        self.assertFalse(table.every_fit.any())
        np.testing.assert_array_equal(table.high_clusters, np.where(table.threshold == 4, 3, 1))
        np.testing.assert_array_equal(table.high_n, np.where(table.threshold == 4, 15, 8))
        np.testing.assert_allclose(table.all_pct, -1.2)
        np.testing.assert_allclose(table.high_pct, -20.)
        np.testing.assert_array_equal(table.event_win, table.threshold == 5)

    def test_refuse_incomplete_and_duplicate(self):
        table = self.panel()
        for z in [table.iloc[1:], pd.concat([table, table.iloc[:1]]), table[table.fold != 3]]:
            with self.assertRaises(ValueError):
                summarize(z)
        with self.assertRaises(ValueError):
            self.read(self.source().iloc[1:])

    def test_mismatched_records(self):
        for col, v in [("fold", 3), ("method", "wrong"), ("all_n", 95),
                       ("high_events", 8), ("point_pass", False), ("all_d", np.nan),
                       ("high_ref_mae", 0.)]:
            x = self.source()
            x.loc[0, col] = v
            with self.assertRaises(ValueError):
                self.read(x)

    def test_inconsistent_risks(self):
        with self.assertRaises(AssertionError):
            self.read(self.source().assign(high_mae=.2))
