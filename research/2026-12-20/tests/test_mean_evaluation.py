import unittest
from io import StringIO

import numpy as np
import pandas as pd

from experiments import mean_evaluation as ev
from experiments import mean_intervals as iv


class TestPriceReplay(unittest.TestCase):
    def test_calibration_replay(self):
        rng = np.random.default_rng(269)
        n = 89
        names = []
        y = rng.normal(size=n)
        weights = rng.uniform(.1, 1.5, n)
        ref = {v:y+rng.normal(size=n) for v in ev.POINTS}
        costs = np.column_stack([y+rng.normal(.04*j, .5, n) for j in range(len(iv.RATIO))])
        for mode in iv.MODES:
            plans, logs = ev.select(ref, costs, mode, y, .5, weights)
            rows = pd.DataFrame(logs).assign(catalogue="toy", seconds=3, fold=2)
            table = pd.read_csv(StringIO(rows.to_csv(index=False, float_format="%.17g")),
                                float_precision="round_trip").set_index(["fold", "seconds", "method"])
            self.assertEqual(plans, ev.replay(table, "toy", 2, 3, mode))
            out = ev.issue(ref, costs, mode, plans)
            names.extend(ev.methods(mode))
            for entry in logs:
                self.assertAlmostEqual(np.average(abs(out[entry["method"]]-y), weights=weights),
                                       entry["cal"])
                self.assertTrue(0. <= entry["price_share"] <= 1.)
                if entry["method"].endswith("_only"):
                    for k in ("first", "second"):
                        self.assertIn(entry[k], (*ev.PRICES, *ev.ms.REPORTS))
            for key, j in ev.fixed(mode).items():
                np.testing.assert_array_equal(out[key], costs[:, j])
        self.assertEqual(len(names), len(set(names)))

    def test_metrics(self):
        anchor = np.arange(4.)
        x, cut = iv.grid(anchor, 2.)
        labels = np.array([2., 4., 1., 2.5])
        shift = labels-anchor
        c = np.maximum(shift[:, None]-x, 0.)
        curve = iv.Curve(x, cut, anchor, shift, c, (labels >= 2.).astype(float))
        d = ev.diagnostics(curve, curve.menu(), labels, np.ones(len(labels)), 2.)
        self.assertEqual(d["call_mse"], 0.)
        self.assertEqual(d["brier"], 0.)
        self.assertEqual(d["high"], 3)
        for j in (1, 4, 16, 64):
            self.assertAlmostEqual(d["real_"+str(j)], d["pred_"+str(j)])

    def test_pool(self):
        rows = pd.DataFrame({"n":[3, 9], "high":[1, 1], "brier":[.2, .4],
                             "uncovered":[0, 1]}).assign(catalogue="toy", seconds=1, fold=0,
                                                         variant="forward")
        pooled = ev.pool(rows).iloc[0]
        self.assertEqual(pooled["n"], 12)
        self.assertEqual(pooled["high"], 2)
        self.assertAlmostEqual(pooled["brier"], .35)
        self.assertEqual(pooled["uncovered"], 1)
