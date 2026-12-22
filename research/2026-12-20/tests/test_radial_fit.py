from io import StringIO
import unittest

import numpy as np
import pandas as pd

from experiments import radial_audit as audit, radial_fit as rf
from experiments.label_panels import Panel
from experiments.transport_fit import linear


class TestRadialFit(unittest.TestCase):
    def test_binding_constraint(self):
        # A relaxed answer can exceed the control limit by less than 2e-13
        # while still needing adjustment to meet a tight feasibility test.
        class Toy:
            bound = 1.
            initial = 0
            rows = []

            def master(self, index, cap):
                return np.array([.500000015]), -.500000015

            def separate(self, v):
                self.rows.append(v)
                return np.array([2.e-5*v[0]*(v[0]-.5), -v[0]])

        q = rf.project(Toy(), np.zeros(1), limit=2)
        self.assertLess(q.values[0], 0.)
        self.assertLessEqual(q.values[1]-q.lower, rf.GAP)
        self.assertAlmostEqual(q.beta[0], .5, places=6)

    @staticmethod
    def setup(rng):
        event = np.repeat(np.arange(24), 4)
        group = event//3
        y = rng.integers(12, 46, 24)[event]/10.
        w = rng.uniform(.1, 1., len(y))
        pool = y+rng.normal(0., .3, len(y))
        bank = dict(pool=pool, high=.75*pool+.25*y+.1,
                    ordinary=.8*pool+.2*y-.1, mix=pool+rng.uniform(-.2, .2, len(y)),
                    prior=pool+.1, quarter=np.rint(pool*10.)/10.)
        return bank, y, event, group, w

    def test_optimization(self):
        args = (*self.setup(np.random.default_rng(264)), 3., 10.)
        for name, task in rf.TASKS.items():
            beta, row = rf.fit(task, *args)
            risk = rf.Risk(task, *args)
            self.assertFalse(row["empty"])
            self.assertLessEqual(abs(row["gap"]), rf.GAP+1.e-12)
            actual = risk.evaluate(beta)
            self.assertLessEqual(actual.values.max(), 1.e-8)
            np.testing.assert_allclose(actual.values, [row["constrained"], row["high"]])
            values = task.design.apply(args[0], args[-2], beta)
            np.testing.assert_allclose(values, risk.b+linear(risk.x, beta))
            if name == "P264_direct":
                for z in np.linspace(0., 1., 101):
                    low, high = risk.evaluate([z]).values
                    if low <= 0.:
                        self.assertGreaterEqual(high+1.e-7, row["high"])

    def test_anchor_fallback(self):
        args = self.setup(np.random.default_rng(921))
        for name, task in rf.TASKS.items():
            beta, row = rf.fit(task, *args, 99., 0.)
            self.assertTrue(row["empty"])
            self.assertTrue(row["fallback"])
            np.testing.assert_array_equal(beta, 0.)
            b = task.design.apply(args[0], 99., beta)
            np.testing.assert_array_equal(b, args[0][task.design.anchor])

    def test_validation(self):
        bank = self.setup(np.random.default_rng(66))[0]
        with self.assertRaises(ValueError):
            rf.Design("high")
        with self.assertRaises(ValueError):
            rf.Task(uncertainty="vote")
        with self.assertRaises(ValueError):
            rf.Design().apply(bank, 3., np.ones(8))
        with self.assertRaises(ValueError):
            rf.Design().apply(bank, 3., np.zeros(5))
        bank["quarter"] = np.zeros(4)
        with self.assertRaises(ValueError):
            rf.Design().inputs(bank, 3.)

    def test_replay(self):
        bank, y, ev, seq, w = self.setup(np.random.default_rng(234))
        target = Panel("toy", "pilot", y, ev, seq, 3., {})
        def batches():
            for k in range(2):
                ix, te = np.flatnonzero(seq%2 != k), np.flatnonzero(seq%2 == k)
                cal, test = [{key:v[i] for key, v in bank.items()} for i in [ix, te]]
                for j in range(3):
                    yield k, j, ix, te, w[ix], 10., cal, test
        prev = pd.DataFrame([dict(catalogue="toy", scale="pilot", fold=k, seconds=d, grid=10.,
                                  method=audit.OLD, size=10, magnitude_scale=.3,
                                  **{f"beta_{i}":0. for i in range(10)})
                             for k in range(2) for d in [1, 3, 5]]).set_index(["fold","seconds"])
        issued, log, grid = audit.forecast(target, batches(), prev)
        self.assertEqual(len(log), len(rf.TASKS)*6)
        saved = pd.read_csv(StringIO(log.to_csv(index=False, float_format="%.17g")),
                            float_precision="round_trip")
        again, _, _ = audit.forecast(target, batches(), prev, saved)
        for k in issued:
            np.testing.assert_array_equal(issued[k], again[k])
        results = audit.compare(target, again, grid)
        self.assertEqual(len(results), 3*(4*len(rf.TASKS)+7))
        self.assertTrue(results.loc[results.stress, "passed"].all())
        saved["grid"] = 0.
        with self.assertRaises(ValueError):
            audit.forecast(target, batches(), prev, saved)
