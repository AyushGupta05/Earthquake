from io import StringIO
import unittest

import numpy as np
import pandas as pd

from experiments import transport_audit as ta
from experiments.label_panels import Panel
from experiments.paired_shortfall import Tail


def toy():
    y = np.repeat(np.array([4., 5., 6., 4.5, 3., 4., 6., 2.]), 2)
    event = np.arange(len(y))//2
    target = Panel("toy", "pilot", y, event, event, 5., {})
    rng = np.random.default_rng(331)
    bank = {k:y[:, None]+rng.normal(size=(len(y), 3)) for k in ta.NAMES}

    def tasks():
        for k in range(2):
            te, ix = (np.flatnonzero(event % 2 == l) for l in (k, 1-k))
            for j in range(3):
                cal, test = ({k:v[idx, j] for k, v in bank.items()} for idx in (ix, te))
                yield k, j, ix, te, np.ones(len(ix)), 10., cal, test
    return target, tasks


class TransportAuditTest(unittest.TestCase):
    def test_reproduction(self):
        t, batches = toy()
        points, df, grid = ta.forecast(t, batches())
        self.assertEqual(len(df), len(ta.tf.TASKS)*2*6)
        self.assertEqual(grid, 10.)
        table = pd.read_csv(StringIO(df.to_csv(index=False, float_format="%.17g")),
                            float_precision="round_trip")
        restored, _, _ = ta.forecast(t, batches(), table)
        for k in points:
            np.testing.assert_array_equal(restored[k], points[k])
        out = ta.comparisons(t, points, grid)
        self.assertEqual(len(out), 3*(3*(len(ta.FITTED)+4)-1))
        self.assertFalse(out.loc[out.stress & ~out.passed].shape[0])
        self.assertLess(out.replay_error.max(), 1.e-10)
        table["scale"] = "archive"
        with self.assertRaises(ValueError):
            ta.forecast(t, batches(), table)

    def test_zero_is_no_tail_win(self):
        t, _ = toy()
        a = t.y+.25
        loss = Tail.fit(abs(a-t.y), np.ones(len(a)))
        for r in [0., .1]:
            score = ta.score(t, a, a, loss, loss, r)
            self.assertFalse(score["passed"])
            self.assertFalse(score["stress"])
            self.assertEqual(0., score["worst_band"])
            self.assertEqual(0, score["changed"])

    def test_shared(self):
        t, _ = toy()
        a = t.y
        b = t.y+np.tile([-1.5, 1.5], len(a)//2)
        def loss(v):
            return Tail.fit(abs(v-t.y), np.ones(len(a)))
        out = ta.score(t, a, b, loss(a), loss(b), 1.)
        self.assertTrue(out["passed"])
        self.assertTrue(out["stress"])
        self.assertAlmostEqual(out["worst"], -.5)
        self.assertAlmostEqual(out["worst_high"], -.5)
        self.assertAlmostEqual(out["delta"], -1.5)
        self.assertAlmostEqual(out["worst_band"], -1.5)
        self.assertAlmostEqual(out["worst_one"], -1.5)

    def test_mismatched(self):
        t, _ = toy()
        with self.assertRaises(ValueError):
            ta.score(t, np.zeros(2), t.y, None, None, .1)
        with self.assertRaises(ValueError):
            ta.restore(dict(method="P261", size=17), {}, 5.)
