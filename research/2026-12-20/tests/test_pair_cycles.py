import unittest

import numpy as np

from experiments.cycle_checks import (attained, comparison, example, fixtures,
                                      range_checks, support_fn, table)
from experiments.pair_cycles import (Auction, Point, barycenter, recover,
                                     segment, utility)


class TestPairCycles(unittest.TestCase):
    def test_nested(self):
        q, y, w = example()
        g = table(q, y, w)
        for stratified in (True, False):
            z = Auction(g, disjoint=stratified).optimize()
            self.assertGreater(z.lower, .01)
            self.assertLess(z.gap, 1.e-8)
            self.assertGreaterEqual((attained(q, y, w, z.p)-z.gains).min(), -1.e-12)
        self.assertLess(Auction(g, shared=True).optimize().upper, 1.e-9)

    def test_support(self):
        q, y, w = example()
        g = table(q, y, w)
        for share in (True, False):
            for split in (True, False):
                oracle = Auction(g, disjoint=split, shared=share, scales=(1., 1.))
                fun = support_fn(g, shared=share, disjoint=split)
                for t in (0., .1, .5, .9, 1.):
                    point, bound = oracle.support(t)
                    x, y = fun(t)
                    self.assertAlmostEqual(bound, (1.-t)*x+t*y)
                    self.assertAlmostEqual(bound, (1.-t)*point.x+t*point.y)
                    rec = recover(point, len(q[0]))
                    np.testing.assert_allclose(oracle.score(rec), [point.x, point.y], atol=1.e-14)
                    self.assertAlmostEqual(barycenter(rec).sum(), 1.)

    def test_random_signed(self):
        g = np.random.default_rng(5).normal(size=(2, 5, 5))
        g = .5*(g+g.transpose(0, 2, 1))
        g[:, 0, 0] = 0.
        self.assertLess(comparison(g, 5, 4, "random")["gap"], 1.e-9)

    def test_product_and_ties(self):
        a, b = Point(.7, -.1, ()), Point(-.1, .5, ())
        val, t = segment(a, b)
        self.assertAlmostEqual(utility(.7-.8*t, -.1+.6*t), val)
        self.assertGreater(val, max(a.utility, b.utility))
        g = np.zeros((2, 3, 3))
        g[:, 1, 1] = [.7, -.1]
        g[:, 2, 2] = [-.1, .5]
        for s in (True, False):
            z = Auction(g, shared=s, scales=(1., 1.)).optimize()
            if s:
                self.assertAlmostEqual(z.lower, val)
            z2 = Auction(g, shared=s, scales=(1., 1.)).optimize(initial=z.edges)
            self.assertEqual(z2.status, "incumbent")
            np.testing.assert_array_equal(z.p, z2.p)

    def test_long_support_and_sharpness(self):
        rows = list(fixtures())
        self.assertEqual(rows[-1]["support"], 64)
        checks = list(range_checks())
        self.assertLess(max(z["gap"]-z["bound"] for z in checks), 1.e-9)

    def test_errors(self):
        with self.assertRaises(ValueError):
            Auction(np.ones((2, 2, 2)))
        with self.assertRaises(ValueError):
            barycenter(np.stack((np.eye(2)/2., np.diag([1., 0.]))))
        with self.assertRaises(ValueError):
            recover(Point(0., 0., (0, 1)), 2)
        a = Auction(np.zeros((2, 3, 3)))
        self.assertEqual(a.optimize().status, "reference")
        with self.assertRaises(ValueError):
            a.support(-1.)
        with self.assertRaises(ValueError):
            a.optimize(initial=np.eye(3))
