import unittest
from itertools import product
from math import log

import numpy as np

from experiments.balanced_checks import direct, four_box, unrestricted_cut, witness_tail
from experiments.balanced_design import (
    allocate, extremal_vector, information, log_cosh, prescribe,
)


class DesignTests(unittest.TestCase):
    def test_information(self):
        z = np.array([0., .001, .1, 1., 8.])
        u = np.tanh(z)
        np.testing.assert_allclose(information(z), .5*((1+u)*np.log1p(u)+(1-u)*np.log1p(-u)),
                                   rtol=1.e-9)
        np.testing.assert_allclose(log_cosh([1.e-10]), [5.e-21], rtol=1.e-12)

    def test_boundary(self):
        for d in ([[0., 0.]], [[1.]], np.empty((1, 0)), [[0., 1., 1.]]):
            design = allocate(d, [.99], .05)
            self.assertEqual(design.margin, 0.)
            self.assertEqual(design.allocation.sum(), 0.)
            self.assertEqual(design.dual, 0.)
        self.assertEqual(allocate([[1.]*40], [0.], .1).margin, 0.)

    def test_closed_form(self):
        d = np.linspace(.1, 4., 60)
        a = allocate([d], [.48], .1)
        self.assertGreater(a.margin, 0.)
        np.testing.assert_allclose(a.allocation[0], np.minimum(d, np.arctanh(.48)/a.tilt))
        self.assertAlmostEqual(a.information, -log(.1), places=11)
        self.assertAlmostEqual(a.dual, a.margin, places=10)
        self.assertAlmostEqual(unrestricted_cut(a.allocation[0], a.cutoff), -log(.1))

    def test_mixed(self):
        s = np.array([.7, .23, .1])
        d = np.random.default_rng(116).uniform(0., 1., (3, 80))
        d[0, ::3] = 0.
        a = allocate(d, s, .02)
        p = np.tanh(a.tilt*a.allocation.sum(axis=0))
        self.assertGreater(a.margin, 0.)
        self.assertAlmostEqual(a.margin, direct(d, s, .02), places=9)
        for k in range(3):
            mask = (s[k]-p) > 1.e-10
            np.testing.assert_allclose(a.allocation[k, mask], d[k, mask])
            mask = (s[k]-p) < -1.e-10
            np.testing.assert_allclose(a.allocation[k, mask], 0., atol=1.e-13)
        for scale in (1.e-10, 7., 1.e8):
            b = allocate(d*scale, s, .02)
            np.testing.assert_allclose(b.allocation/scale, a.allocation, atol=2.e-14)
            self.assertAlmostEqual(b.cutoff/scale, a.cutoff, places=11)

    def test_grid(self):
        d = np.array([[2, 1, 2], [1, 1, 0]])
        s = np.array([.93, .4])
        a = allocate(d, s, .36)
        self.assertGreater(a.margin, 0.)
        tilts = np.geomspace(.02, 8., 201)
        for x in product(*(range(j+1) for j in d.ravel())):
            q = np.asarray(x).reshape(d.shape)
            v = q.sum(axis=0)
            cost = ((log_cosh(tilts[:, None]*v).sum(axis=1)-log(.36))/tilts).min()
            self.assertLessEqual(float((s*q.sum(axis=1)).sum())-cost, a.margin+1.e-12)

    def test_tied_tiers_and_permutation(self):
        g = np.repeat(np.arange(8, 200, 3), 10)
        t = np.tile([0]*2+[1]*8, 64)
        d = np.random.default_rng(30).uniform(size=len(g))
        d[0] = 0.
        moving, a = prescribe(d, g, t, [.8, .3], .05)
        self.assertTrue(((0. <= moving) & (moving <= d)).all())
        self.assertAlmostEqual(moving.sum(), a.allocation.sum())
        self.assertGreater(a.margin, 0.)
        for i in range(2):
            for j in np.unique(g):
                mask = (t == i) & (g == j) & (d > 0.)
                v = moving[mask]/d[mask]
                self.assertLess(np.ptp(v), 1.e-14)
        q = np.random.default_rng(67).permutation(len(g))
        w, _ = prescribe(d[q], 300-g[q], t[q], [.8, .3], .05)
        np.testing.assert_allclose(w, moving[q], atol=1.e-13)

    def test_empty(self):
        z = np.array([], dtype=int)
        x, a = prescribe([], z, z, [.6], .1)
        self.assertFalse(len(x))
        self.assertEqual(a.margin, 0.)

    def test_bad(self):
        for d, s, p in (([[1], [2]], [.1, .9], .01), ([], [], .05), ([[0]], [1.], .05),
                        ([[np.inf]], [.9], .1), ([[-1.]], [.5], .02), ([[1]], [.5], 0.)):
            with self.assertRaises(ValueError):
                allocate(d, s, p)
        with self.assertRaises(ValueError):
            prescribe([2], [0], [3], [.2], .05)
        with self.assertRaises(ValueError):
            extremal_vector([1, 2], 5)

    def test_witness(self):
        for m in range(1, 8):
            d = np.arange(1, m+1)
            for b in range(int(d.sum()+1)):
                w = extremal_vector(d, b)
                self.assertAlmostEqual(w.sum(), b)
                self.assertTrue(np.all(abs(w) <= d))
                self.assertLessEqual(int((abs(w) < d).sum()), 1)
        self.assertEqual(four_box([3, 3, 3, 3], 3)[0], 4)
        r = witness_tail(11, .25)
        w = extremal_vector(np.ones(11), 2.75)
        values = (np.array(list(product([-1., 1.], repeat=11)))*w).sum(axis=1)
        self.assertAlmostEqual(np.exp(r["log_probability"]), np.mean(values > 2.75))
