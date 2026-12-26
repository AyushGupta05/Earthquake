import unittest

import numpy as np
from scipy.optimize import linprog

from experiments.fold_fraction import Frontier


def independent(r, u, y, high, tag, x):
    group, gi = np.unique(tag, return_inverse=True)
    n, m = len(y), len(group)
    a = np.eye(m)[gi]*(u-r)[:, None]
    b = np.r_[np.c_[a, -np.eye(n)], np.c_[-a, -np.eye(n)],
              np.c_[-a[high].sum(axis=0)[None, :], np.zeros((1, n))]]
    rhs = np.r_[y-r, r-y, (r-x)[high].sum()]
    fit = linprog(np.r_[np.zeros(m), np.ones(n)], b, rhs, bounds=[(0., 1.)]*m+[(0., None)]*n)
    if not fit.success:
        raise ValueError(fit.message)
    return fit.fun/n


class TestFractions(unittest.TestCase):
    def test_independent(self):
        rng = np.random.default_rng(4984)
        for k in range(100):
            n = rng.integers(2, 25)
            r = rng.integers(-2, 5, n)/4.
            u = r+rng.integers(0, 5, n)/4.
            y = rng.integers(-4, 9, n)/4.
            y[0] = 3.
            high = y >= 2.
            tag = rng.integers(0, 7, n)
            f = Frontier(r, u, y, high, tag)
            for a in (r, u, r+rng.random(n)*(u-r)):
                x = f.best(a)
                self.assertGreaterEqual(x.saving+1.e-11, x.required)
                self.assertAlmostEqual(x.mae, independent(r, u, y, high, tag, a), places=9)
                self.assertAlmostEqual(x.lower, x.mae, places=9)

    def test_reallocation(self):
        r, u = np.zeros(6), np.ones(6)
        y = np.r_[2., 2., 0., 0., 0., 2.]
        tags = np.r_[4, 4, 5, 5, 5, 5]
        f = Frontier(r, u, y, y > 1., tags)
        opt = f.best(u*.5)
        np.testing.assert_allclose(opt.alpha, [1., 0.])
        opt = f.best(u*.9)
        np.testing.assert_allclose(opt.alpha, [1., .7])
        self.assertAlmostEqual(opt.price, 2.)

    def test_no_movement(self):
        r = np.r_[1., 2.]
        f = Frontier(r, r, r, r >= 1., np.r_[5, 6])
        self.assertEqual(f.best(r).lower, 0.)
        with self.assertRaises(ValueError):
            f.best(np.ones(2))

    def test_zero_high_capacity(self):
        r = np.zeros(3)
        f = Frontier(r, np.r_[0., 1., 1.], np.r_[2., .5, .75],
                     np.array([True, False, False]), np.arange(3))
        np.testing.assert_allclose(f.best(r).alpha, [0., .5, .75])

    def test_reject(self):
        with self.assertRaises(ValueError):
            Frontier([0.], [1.], [.2], [True], [0])
        with self.assertRaises(ValueError):
            Frontier([0.], [1.], [2.], [False], [0])
