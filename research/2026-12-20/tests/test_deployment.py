import unittest
from pathlib import Path

import numpy as np

from experiments.decision import FREE, HEADS, free_only, load_decision
from experiments.prefix_check import resample_prefix


class Deployment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = Path(__file__).resolve().parents[1]/"results"
        rng = np.random.default_rng(71)
        n = 113
        cls.p = {k: rng.gamma(.05, 1., size=(n,101)) for k in HEADS}
        for v in cls.p.values():
            v[:,60:] *= 0.4
            v /= v.sum(1, keepdims=True)

    def test_batch_independent_protected(self):
        for sec in (1, 3, 5):
            call = load_decision(self.base, "geofon", 0, sec)
            full = call(self.p)
            self.assertEqual(full["P5"].shape, (113,))
            f = free_only({h:self.p[h] for h in FREE}, 7)
            np.testing.assert_array_equal(full["free_no_price"], f)
            for i in [0, 4, 10]:
                alone = call({k:a[i:i+1] for k,a in self.p.items()})
                for name,v in alone.items():
                    np.testing.assert_allclose(v[0], full[name][i], rtol=0, atol=1e-10)
            r = full["mix"]
            for a in full.values():
                np.testing.assert_array_equal(r >= 3.95, a >= 3.95)
                self.assertTrue((a >= r).all())
                self.assertTrue((a <= np.maximum(r, 14-r)).all())
            for t in (6.95,7):
                np.testing.assert_array_equal(r >= t, full["P5_margin_both"] >= t)

    def test_one_deadline_no_other_data(self):
        f = load_decision(self.base, "geofon", 2, 3)
        for bad in ({}, {**self.p, "future": self.p["mix"]},
                    {k:v[:,None,:] for k,v in self.p.items()},
                    {**self.p, "mix": np.zeros_like(self.p["mix"])},
                    {**self.p, "eqgr": -self.p["eqgr"]},
                    {**self.p, "mixgr": np.full_like(self.p["mixgr"], np.nan)}):
            with self.assertRaises(ValueError):
                f(bad)
        with self.assertRaises(ValueError):
            load_decision(self.base, "geofon", 2, 4)

    def test_resample_causality_by_rate(self):
        rate = np.array([20., 25., 40., 50., 80., 100., 200.])
        x = np.random.default_rng(123).normal(size=(len(rate), 3, 1200))
        for sec in (1, 3, 5):
            changed = x.copy()
            for i, h in enumerate(rate):
                changed[i, :, int(h*sec):] = np.nan
            after = resample_prefix(changed, rate, sec)
            self.assertTrue(np.isfinite(after).all())
            np.testing.assert_array_equal(resample_prefix(x, rate, sec), after)
            self.assertEqual(after.shape, (len(rate), 3, 100*sec))


if __name__ == "__main__":
    unittest.main()
