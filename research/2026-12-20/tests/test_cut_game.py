import itertools
import json
import unittest

import numpy as np
from scipy.optimize import linprog

from experiments.cut_game import GroupLoss, saddle, solve
from experiments.cut_mixture import Mixture, actions
from experiments.cut_oracle import LinearOracle


def exhaustive(a, b, t):
    # Independent enumeration using one expression per adjacent slice.
    n = len(a)
    tables = []
    for mask in (a < b, b < a):
        lo, hi = np.minimum(a[mask], b[mask]), np.maximum(a[mask], b[mask])
        z = lo[:, None] + t[None, :] * (hi-lo)[:, None]
        values = np.unique(np.r_[z.ravel(), -1., 10.])
        patterns = set()
        for cuts in itertools.combinations_with_replacement(values, len(t)-1):
            x = np.array(cuts[::-1]).clip(z[:, :-1], z[:, 1:])
            patterns.add(tuple(lo + (x-z[:, :-1]).sum(1)))
        rows = np.zeros((len(patterns), n))
        rows[:, mask] = np.asarray(list(patterns))-a[mask]
        tables.append(rows)
    return (tables[0][:, None] + tables[1][None, :]).reshape(-1, n)


def lp(a, y, basis, w, beta):
    m, n = basis.shape
    norm = w / (w @ abs(basis).max(0))[:, None]
    # epigraph of every absolute error and of the largest group loss
    obj = np.r_[np.zeros(m+n), 1.]
    mat = np.block([[basis.T, -np.eye(n), np.zeros((n, 1))],
                    [-basis.T, -np.eye(n), np.zeros((n, 1))],
                    [beta*norm@abs(basis.T), norm, -np.ones((len(w), 1))]])
    rhs = np.r_[y-a, a-y, norm @ abs(y-a)]
    res = linprog(obj, A_ub=mat, b_ub=rhs, A_eq=np.r_[np.ones(m), np.zeros(n+1)][None, :],
                  b_eq=[1.], bounds=[(0., None)]*(n+m)+[(None, None)], method="highs")
    assert res.success
    return res.fun


class CutGameTest(unittest.TestCase):
    def test_linear_oracle_matches_every_vertex(self):
        rng = np.random.default_rng(2291)
        t = np.array([0., .3, .7, 1.])
        for a, b in (([0, 0, 2, 5], [2, 4, 0, 5]), ([1, 2, 3], [3, 3, 4]),
                     ([4, 3, 2], [1, 2, 2])):
            a, b = np.asarray(a), np.asarray(b)
            col = exhaustive(a, b, t)
            oracle = LinearOracle(a, b, t)
            for _ in range(24):
                v = rng.normal(size=len(a))
                rule, shift, cost = oracle.search(v)
                self.assertAlmostEqual((col @ v).min(), cost, places=9)
                self.assertAlmostEqual(shift @ v, cost, places=9)
                np.testing.assert_allclose(Mixture(t, [rule], [1]).predict(a, b), a+shift,
                                           atol=1.e-13)

    def test_full_lp_and_anytime_bounds(self):
        rng = np.random.default_rng(31)
        a = np.array([0., 0., 1., 5., 4., 2.])
        b = np.array([4., 5., 3., 0., 1., 1.])
        col = exhaustive(a, b, np.linspace(0, 1, 3))
        for _ in range(12):
            y = rng.uniform(-1., 7., len(a))
            w = rng.uniform(.1, 3., (3, len(a)))
            w[1, :2] = 0.
            beta = float(rng.uniform(0., .4))
            target = lp(a, y, col, w, beta)
            for length in (1, 2, 80):
                sol = solve(a, b, y, w, 2, beta, tolerance=1.e-8, iterations=length)
                self.assertLessEqual(sol.lower, target + 1.e-7)
                self.assertGreaterEqual(sol.value, target - 1.e-7)
                self.assertLessEqual(sol.value, 1.e-8)
                if length == 80:
                    self.assertLess(sol.gap, 1.e-7)
                    self.assertAlmostEqual(target, sol.value, places=6)
                    x = sol.model.predict(a, b)
                    loss = w@(abs(x-y)-abs(a-y)+beta*abs(x-a)) / (w@abs(b-a))
                    self.assertAlmostEqual(loss.max(), sol.value, places=8)

    def test_simple_blends_and_inactive_groups(self):
        a, b = np.array([1., 1., 2.]), np.array([3., 3., 2.])
        y = np.array([1.5, 2.5, 8.])
        w = np.eye(3)
        for family in ("full", "oriented", "scalar"):
            result = solve(a, b, y, w, family=family)
            out = result.model.predict(a, b)
            np.testing.assert_allclose(out, [1.5, 1.5, 2.], atol=1.e-7)
            self.assertAlmostEqual(result.value, -.25)
            self.assertTrue(result.converged)
            for c in (np.zeros_like(w), w[2:]):
                sol = solve(a, b, y, c, family=family)
                np.testing.assert_array_equal(sol.model.predict(a, b), a)
        sol = solve(a, a, y, w)
        np.testing.assert_array_equal(sol.model.predict(a, a), a)
        # The output of the mixed rules may strictly improve on drawing one.
        sol = solve(a, b, a+.5*(b-a), w, family="scalar")
        self.assertAlmostEqual(sol.value, -.5)
        self.assertEqual(len(sol.model.weights), 2)

    def test_compression_is_ordered_and_uniform_on_unseen_points(self):
        rng = np.random.default_rng(218)
        a, b = rng.uniform(-1, 10, (2, 2002))
        b[::4] = a[::4]
        levels = np.array([0., .17, .31, .76, 1.])
        c = np.sort(rng.uniform(-1., 10., (29, 2, 4)), axis=-1)[..., ::-1]
        m = Mixture(levels, c, np.r_[np.zeros(2), rng.uniform(size=27)])
        target = m.predict(a, b)
        np.testing.assert_array_equal(target, Mixture.restore(json.loads(
            json.dumps(m.export()))).predict(a, b))
        for n in (1, 2, 7, 16, 53):
            f = m.compress(n)
            self.assertTrue((np.diff(f.cuts, axis=0) >= 0.).all())
            rows = np.asarray(list(actions(a, b, levels, f.cuts)))
            self.assertTrue((np.diff(rows, axis=0) >= 0.).all())
            self.assertTrue((abs(target - f.predict(a, b)) <= abs(b-a)/(2*n) + 2.e-14).all())

    def test_midpoint_ties_and_invalid_inputs(self):
        t = [0., .5, 1.]
        c = np.array([[[7., 2.], [8., 5.]], [[5., 3.], [8., 2.]]])
        m = Mixture(t, c, [1., 1.])
        np.testing.assert_equal(m.compress(1).cuts[0], np.min(c, axis=0))
        for n in (True, 0, -1, .1):
            with self.assertRaises(ValueError):
                m.compress(n)
        for args in ((t, c, [1., -1.]), (t, c, [0., 0.]), (t, c[:, :, ::-1], [1., 1.]),
                     ([0., np.nan, 1.], c, [1., 1.])):
            with self.assertRaises(ValueError):
                Mixture(*args)
        for w in ([-1], [[-1]], [[np.inf]], [[1., 2.]]):
            with self.assertRaises(ValueError):
                solve([1.], [2.], [2.], w)
        with self.assertRaises(ValueError):
            GroupLoss([1.], [1.], [0.], [[1.]])
        with self.assertRaises(ValueError):
            saddle(np.array([[np.nan]]))
        with self.assertRaises(ValueError):
            solve([1.], [2.], [5.], [[1.]], family="bad")
