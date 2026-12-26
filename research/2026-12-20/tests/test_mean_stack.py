import unittest
from unittest.mock import patch

import numpy as np
from scipy.optimize import linprog
from threadpoolctl import threadpool_limits

from experiments import mean_stack as ms
from experiments import mean_inputs as mi


class TestMeanStack(unittest.TestCase):
    def test_cost_lp(self):
        rng = np.random.default_rng(268)
        for n in (1, 3, 9, 14):
            for _ in range(10):
                a, h = rng.uniform(0., 1., (2, n))
                for cap in (a.min(), a.max(), rng.uniform(a.min(), a.max())):
                    i, j, beta, overall, high = ms.frontier(a, h, cap)
                    lp = linprog(h, A_ub=[a], b_ub=[cap], A_eq=[np.ones(n)], b_eq=[1.])
                    self.assertTrue(lp.success)
                    self.assertAlmostEqual(high, lp.fun, places=9)
                    self.assertAlmostEqual((1.-beta)*h[i]+beta*h[j], high)
                    self.assertAlmostEqual((1.-beta)*a[i]+beta*a[j], overall)
                    self.assertLessEqual(overall, cap)
                    self.assertTrue(0. <= beta <= 1.)

    def test_only_calibration_labels(self):
        rng = np.random.default_rng(2)
        group = np.repeat(np.arange(30), 5)
        x = rng.normal(size=(len(group), 4))
        test = rng.normal(size=(17, 4))
        a, b = x[:, 0], test[:, 0]
        y = a+.8*x[:, 2]
        w = rng.uniform(.5, 1., len(a))
        with threadpool_limits(limits=1), patch.object(ms, "fit", wraps=ms.fit) as calls:
            cal, held = ms.controls((a, x), (b, test), y, w, group, .5)
        split = ms.block_split(group)
        self.assertEqual(calls.call_count, 24)
        for i, call in enumerate(calls.call_args_list):
            use = split != (i % 4)
            np.testing.assert_array_equal(call.args[0], x[use])
            np.testing.assert_array_equal(call.args[1], (y-a)[use])
        self.assertEqual(tuple(cal), ms.CONTROL)
        self.assertTrue(all(v.shape == (17,) for v in held.values()))

    def test_select(self):
        y = np.arange(5.)
        w = np.array([.1, .2, .3, .4, 1.])
        cal = dict(a=y+.5, b=np.zeros(5), c=y+.3, d=y+np.array([1., 1., 1., 1., 0.]))
        plans, logs = ms.select(cal, y, 4., w, anchors=("a", "b"))
        for row in logs:
            a = plans[row["method"]].issue(cal)
            self.assertAlmostEqual(np.average(abs(a-y), weights=w), row["cal"])
            self.assertLessEqual(row["cal"], row["cap"]+1.e-12)
            self.assertAlmostEqual(row["high_cal"], abs(a[-1]-4.))
        for plan in ms.select(cal, y, 10., w, anchors=("a",))[0].values():
            np.testing.assert_array_equal(plan.issue(cal), cal["c"])

    def test_duration_and_derived_inputs(self):
        rng = np.random.default_rng(52)
        raw = {k:rng.random((11, 3, 101)) for k in mi.HEADS}
        source = mi.summarize(raw, 0, 5., 11)
        for h in raw:
            raw[h][:, 1:] = np.nan
        np.testing.assert_array_equal(mi.summarize(raw, 0, 5., 11), source)
        points = {k:rng.random(11) for k in mi.REPORTS}
        for k in ("mix", "pool"):
            points[k] = source[:, mi.FIELDS.index(k+"_median")]
        mi.aligned(source, {k:v[:4] for k, v in points.items()},
                   {k:v[4:] for k, v in points.items()})
        anchor, x = mi.design(source, points)
        np.testing.assert_allclose(anchor, .5*(points["pool"]+points["plain"]))
        points.update(high=np.full(11, np.nan), prior=np.ones(11))
        np.testing.assert_array_equal(x, mi.design(source, points)[1])
        with self.assertRaises(AssertionError):
            mi.aligned(source, {k:v[:4] for k, v in points.items()},
                       {k:v[4:][::-1] for k, v in points.items()})

    def test_bad_roles(self):
        p = np.zeros(7)
        with self.assertRaises(ValueError):
            ms.frontier(p, p, -1.)
        with self.assertRaises(ValueError):
            ms.frontier(p, np.ones(3), 0.)
        with self.assertRaises(ValueError):
            ms.select({"a":p}, p, 2., p+1.)
        with self.assertRaises(ValueError):
            ms.select({"a":p}, p, 2., p, anchors=("a",))
        with self.assertRaises(ValueError):
            ms.select({"a":p}, p, 2., p+1., shares={"x":1.1}, anchors=("a",))
