"""P109. Check the numeric task audit without requiring any public data."""
import unittest

import numpy as np
import pandas as pd

from experiments.ird_split import REPEATS
from experiments.movement_audit import assess
from experiments.movement_numeric import aggregate, decisions, summarize
from experiments.prox_numeric import RANGE


class NumericTests(unittest.TestCase):
    def test_numeric_transfer(self):
        rng = np.random.default_rng(995)
        f, c, p = [], [], []
        for seed in REPEATS:
            x = rng.uniform(.1, 3., 71)
            y = rng.uniform(.1, 3., 71)
            z = rng.uniform(.1, 3., 19)
            label = rng.uniform(.1, 4., 19)
            out, table, info = decisions(x, x+.3, y, 2., z, z+.2)
            f.append(pd.DataFrame(dict(ix=np.arange(len(z)), y=label, seed=seed, r=z,
                                       v=z+.2, t=2., **out)))
            meta = dict(dataset="sample", family="a", direction="low", incumbent="pool")
            c.extend(dict(**meta, **r) for r in assess(table, z, out["full"], z+.2, label))
            p.append({**info, **meta, "inverted": 0, "mass_error": 0., "test_distance": 0.,
                      "order_shift": False, "high_loss": False})
        frame = pd.concat(f, ignore_index=True)
        scores = pd.DataFrame(aggregate(frame, tuple(out), 19)).set_index("method")
        curve, areas = summarize(pd.DataFrame(c), pd.DataFrame(p))
        row = curve[curve.level == .5].iloc[0]
        self.assertEqual(len(areas), 1)
        self.assertAlmostEqual(row.saving/row.n/RANGE, -scores.loc["P108", "half_change"])
        self.assertAlmostEqual(row.transfer/row.high/RANGE, -scores.loc["P108", "half_tail"])
        self.assertTrue((scores.harmful == 0).all())
        self.assertTrue(scores.loc["full", "tie"])
        self.assertEqual(scores.loc["half", "lost_high"], 0)
        self.assertAlmostEqual(areas.held_area.iloc[0],
                               np.trapezoid(curve.saving/curve.n/RANGE, x=curve.level))
        with self.assertRaises(AssertionError):
            list(aggregate(frame.iloc[:-1], tuple(out), 19))

    def test_invalid_cutoff(self):
        x = np.arange(5, dtype=float)
        with self.assertRaises(ValueError):
            decisions(x, x, x, 0., x, x)
