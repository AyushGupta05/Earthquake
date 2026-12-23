import unittest

import numpy as np
import pandas as pd

from experiments import decision_tables as t


class Decision(unittest.TestCase):
    def test_thresholds(self):
        rows = []
        for name in t.ev.FINAL:
            for stage, n, count in (("time", 4, 3), ("earthquake", 15, 8), ("shuffle", 4, 0)):
                for i in range(n):
                    rows.append(dict(task=i, seconds=1, stage=stage, method=name, added=i < count,
                                     supported=True, principal=stage != "shuffle", robust=stage != "shuffle"))
        frame = pd.DataFrame(rows)
        self.assertTrue(t.simultaneous(frame).qualifies.all())
        for k in ("added", "principal", "robust", "supported"):
            temp = frame.copy()
            temp.at[0, k] = False
            self.assertEqual(t.simultaneous(temp).qualifies.tolist(), [False, True])
        with self.assertRaises(ValueError):
            t.simultaneous(frame.iloc[1:])

    def test_units(self):
        v = pd.DataFrame(dict(n=[1, 9], high=[1, 1], delta=[1., -1.], delta_high=[.5, -.5],
                              base=[11., 1.], base_high=[11., 1.]))
        self.assertAlmostEqual(t.percentage(v), -40.)
        self.assertAlmostEqual(t.percentage(v, "_high"), 0.)
        v.at[1, "high"] = 0
        self.assertTrue(np.isnan(t.percentage(v, "_high")))

    def test_one_cell(self):
        rng = np.random.default_rng(592)
        y = np.array([1., 2., 3., 4.]*8)
        sample = t.ev.Sample(y, 3., np.arange(len(y)), family=8)
        predictions = {k:rng.uniform(2., 3., len(y)) for k in t.store.names("time")}
        predictions["P248"] = y
        predictions["catExpandedMAE"] = y.copy()
        a = t.ev.evaluate("time", "news", 0, sample, predictions)
        rows = pd.DataFrame(a["pairs"]).assign(n=len(y), high=16)
        flags = t.decisions("time", rows).set_index("method")
        self.assertTrue(flags.loc["P248","both"])
        self.assertFalse(flags.loc["P248","principal"])
        self.assertTrue(flags.loc["P248","added"])
        selection = rows[(rows.method == "P248") & (rows.reference == "pool")]
        report = t.comparison("time", selection)
        self.assertNotIn("pooled_pct", report)
        self.assertEqual(report["passes"], 1)
