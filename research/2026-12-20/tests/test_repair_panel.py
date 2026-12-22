import unittest
from io import StringIO

import numpy as np
import pandas as pd

from experiments import repair_panel as rp


class TestRepairPanel(unittest.TestCase):
    def test_price_replay(self):
        rng = np.random.default_rng(272)
        n = 64
        anchor = rng.uniform(3., 5.5, n)
        y = rng.normal(anchor, .7)
        p = len(rp.iv.OFFSETS)
        controls = {k:rng.normal(anchor, .4) for k in (*rp.ev.POINTS, "P268")}
        controls["anchor"] = anchor
        signals = dict(means=rng.normal(.1, .3, (n, p)), probability=rng.uniform(size=(n, p)),
                       inclusive=rng.uniform(0., .3, n))
        curves = rp.iv.curves(controls, signals, 5.)
        w = rng.uniform(.05, 1., n)
        plans, logs = rp.select(controls, curves, y, 5., w)
        df = pd.DataFrame(logs).assign(seconds=3, catalogue="toy", fold=2)
        table = pd.read_csv(StringIO(df.to_csv(index=False, float_format="%.17g")),
                            float_precision="round_trip").set_index(["fold", "seconds", "method"])
        result = rp.load(table, 2, 3, "toy")
        self.assertEqual(plans, result)
        self.assertEqual(len(plans), 7)
        previous = rp.ms.Mix("price_4", "price_1", .25)
        count = 0
        for _, d, _, _, out in rp.issued(controls, plans, curves, previous):
            self.assertTrue(all(np.min(v) >= -1.e-12 for v in d.losses()))
            count += 1
        self.assertEqual(count, 6)
        self.assertEqual(set(out), {*rp.METHODS, "P268", "P269"})
        for row in logs:
            self.assertAlmostEqual(row["cal"], np.average(abs(out[row["method"]]-y), weights=w))
        with self.assertRaises(ValueError):
            rp.load(table, 2, 3, "other")
