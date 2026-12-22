import unittest

import numpy as np

from experiments.midpoint import Law, DIRECT, PREVIOUS, MODEL, JOINT, continuous, recover
from experiments.midpoint_checks import independent_score, lp_support, bracket
from experiments.pair_cycles import Auction
from experiments.projection import UniformBins


class MidpointTest(unittest.TestCase):
    def data(self, m=8):
        rng = np.random.default_rng(200)
        x = rng.uniform(size=(33, 21))
        x[:3, 10:] = 0.
        y = rng.uniform(-1., 1., len(x))
        y[:3] = [-1., .25, 2.]
        q = rng.normal(size=(len(y), m))
        q[:, 1] = y+.4*q[:, 1]
        q[1, -1] = y[1]
        f = UniformBins(x, -1., .1)
        s = np.arange(len(x))//3
        w = rng.uniform(.1, 1., len(x))
        return f, q, y, .25, s, w

    def test_reproduction(self):
        f, q, y, t, s, w = self.data()
        for kw in (dict(seed=72), dict(split=s%3)):
            a, old, _ = recover(f, q, y, t, s, w, **kw)
            obj = Law(f, q, y, t, w, a)
            tabs = obj.tables(old)
            for name in (DIRECT, MODEL, PREVIOUS, JOINT):
                z = (q[:, 1]+q[:, 5])*.5
                np.testing.assert_allclose(independent_score(obj, z, name),
                                           tabs[name][:, 1, 5], atol=1.e-12)
                np.testing.assert_array_equal(tabs[name], tabs[name].transpose(0, 2, 1))
                r = Auction(tabs[name]).optimize()
                self.assertGreaterEqual(min(obj.score(r.p, name)-r.gains), -1.e-10)

    def test_continuous(self):
        f, q, y, t, s, w = self.data()
        obj = Law(f, q, y, t, w, np.ones((len(q), 2)))
        r = Auction(obj.tables()[DIRECT]).optimize()
        c = continuous(obj, r.p, r.scales, source=DIRECT, absolute=1.e-8, relative=1.e-7)
        a, b = bracket(lp_support(q, y, t, w, r.scales))
        self.assertLessEqual(c.lower, b+1.e-8)
        self.assertGreaterEqual(c.upper, a-1.e-8)
        self.assertLess(b-c.lower, 1.e-5)

    def test_refinement(self):
        f, q, y, t, s, w = self.data(23)
        obj = Law(f, q, y, t, w, np.full((len(q), 2), .7))
        r = Auction(obj.tables()[PREVIOUS]).optimize()
        c = continuous(obj, r.p, r.scales)
        self.assertGreaterEqual(c.lower+1.e-11, r.lower)
        self.assertGreaterEqual(c.upper, c.lower)
        np.testing.assert_allclose(c.gains, obj.score(c.p))

    def test_extreme(self):
        f, q, y, t, s, w = self.data()
        a = np.zeros((len(q), 2))
        obj = Law(f, q, y, 10., w, a)
        self.assertFalse(obj.tables()[PREVIOUS][1].any())
        self.assertFalse(obj.score(np.ones(q.shape[1])/q.shape[1])[1])
        with self.assertRaises(ValueError):
            Law(f, q[:-1], y, t, w, a)
        with self.assertRaises(ValueError):
            Law(f, q, y, t, w, a+1.1)
        with self.assertRaises(ValueError):
            recover(f, q, y, t, s, w, split=s%2)
