import unittest
from io import StringIO

import numpy as np
import pandas as pd

from experiments import radial_line as audit, step_policy as sp
from experiments.label_panels import Panel


class TestStepPolicy(unittest.TestCase):
    def test_ordinary(self):
        rng = np.random.default_rng(27)
        for n in (1, 7, 100):
            for _ in range(20):
                y = rng.normal(size=n)
                b = y+rng.normal(size=n)
                h = b+rng.normal(size=n)
                h[0] = b[0]
                w = rng.uniform(.1, 1., n)
                for loss, exponent in [("absolute", 1), ("least_squares", 2)]:
                    alpha = sp.simple(b, h, y, w, loss)
                    self.assertTrue(0. <= alpha <= 1.)
                    v = np.r_[alpha, np.linspace(0., 1., 501)]
                    costs = np.sum(w*abs(b+v[:, None]*(h-b)-y)**exponent, axis=1)
                    self.assertLessEqual(costs[0], costs.min()+1.e-12)

    def test_endpoints(self):
        bank = dict(pool=np.array([2.02, 3.08]), high=np.array([3.02, 2.08]))
        for key, result in [("rounded", [2., 3.1]), ("eighth", [2.1, 3.]),
                            ("raw", [2.27, 2.83]), ("half", [2.5, 2.6])]:
            b, h = sp.endpoints(bank, 10., key)
            np.testing.assert_allclose(b, result)
            np.testing.assert_allclose(h, bank["high"])
        with self.assertRaises(ValueError):
            sp.Setting("bad")
        with self.assertRaises(ValueError):
            sp.issue(sp.Setting(), bank, 10., 1.1)

    def test_replay(self):
        rng = np.random.default_rng(265)
        event = np.repeat(np.arange(16), 3)
        y = np.round(np.arange(48)//6 % 2+3.5, 1)
        t = 4.
        target = Panel("toy", "pilot", y, event, event, t, {})
        pool = y+rng.normal(size=len(y))
        h = .8*pool+.2*y
        bank = dict(pool=pool, mix=pool+.2, high=h, quarter=np.round(.75*pool+.25*h, 1),
                    prior=pool-.1)
        def tasks():
            for k in range(2):
                te, ix = [np.flatnonzero(event%2 == i) for i in (k, 1-k)]
                cal, test = [{key:v[i] for key, v in bank.items()} for i in (ix, te)]
                for j in range(3):
                    yield k, j, ix, te, np.ones(len(ix)), 10., cal, test
        prev = []
        for k, j, ix, _, w, res, cal, test in tasks():
            alpha, log = sp.rf.fit(sp.rf.TASKS[sp.DIRECT], cal, y[ix], event[ix],
                                   event[ix], w, t, res)
            prev.append(dict(fold=k, grid=res, seconds=audit.DURATIONS[j], catalogue="toy",
                             scale="pilot", size=log["size"], beta_0=alpha[0]))
        prev = pd.DataFrame(prev).set_index(["fold", "seconds"])
        result, reports, grid = audit.forecast(target, tasks(), prev)
        self.assertEqual(len(reports), 6*len(sp.RULES))
        table = pd.read_csv(StringIO(reports.to_csv(index=False, float_format="%.17g")),
                            float_precision="round_trip")
        copy, _, _ = audit.forecast(target, tasks(), prev, table)
        for key in result:
            np.testing.assert_array_equal(result[key], copy[key])
        df = audit.compare(target, result, grid)
        self.assertEqual(len(df), 3*(3*len(sp.RULES)-1))
        self.assertTrue(df.loc[df.stress, "passed"].all())
        table["grid"] = 0.
        with self.assertRaises(ValueError):
            audit.forecast(target, tasks(), prev, table)
