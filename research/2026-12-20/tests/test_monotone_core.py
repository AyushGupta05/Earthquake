from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from experiments.monotone_audit import evaluate, menu
from experiments.monotone_core import Problem, dual, fit
from experiments.stratified_oracle import populations


def direct(x, y, q, w, groups, k):
    n = len(y)
    eye = np.eye(2*n+1)
    lhs, rhs = [], []
    for i in range(n):
        for sign in (-1., 1.):
            lhs.append(sign*eye[i]-eye[i+n])
            rhs.append(sign*y[i])
        for j in range(n):
            if groups[i] == groups[j] and (x[i] <= x[j] or np.isfinite(k)):
                lhs.append(eye[i]-eye[j])
                rhs.append(0. if x[i] <= x[j] else k*(x[i]-x[j]))
    for a in w.T:
        lhs.append(np.r_[np.zeros(n), a, -1.])
        rhs.append(a@abs(y-q))
    lp = linprog(eye[-1], lhs, rhs, bounds=(None, None), method="highs-ipm")
    if not lp.success:
        raise AssertionError(lp.message)
    return lp.fun


class MonotoneTests(unittest.TestCase):
    def test_bounds(self):
        rng = np.random.default_rng(148)
        for k in (0., .25, 1., 4., np.inf):
            for trial in range(20):
                n = rng.integers(5, 20)
                x = rng.integers(-4, 5, n)/3.
                y = rng.integers(-5, 6, n)/2.
                q = rng.normal(size=n)
                a = rng.integers(0, 4, n)
                a[0] = 1
                y[0] = 2.
                w = populations(y, 1.5, a)
                groups = rng.integers(0, 3, n)
                opt = direct(x, y, q, w, groups, k)
                p = Problem(x, y, q, w, groups, k)
                z = p.solve(tol=1.e-9)
                self.assertAlmostEqual(opt, z.upper, places=7)
                self.assertAlmostEqual(opt, z.lower, places=7)
                self.assertLess(z.scalar_gap, 1.e-8)
                np.testing.assert_allclose(w.T@(abs(z.f-y)-abs(q-y)), z.delta, atol=1.e-10)
                for g in np.unique(groups):
                    s = np.flatnonzero(groups == g)
                    ix = s[x[s].argsort()]
                    d = np.diff(z.f[ix])
                    self.assertTrue(np.all(d >= -1.e-10))
                    self.assertTrue(np.all(d[np.diff(x[ix]) == 0.] == 0.))

    def test_tied_weighted_block(self):
        x = [0., 0., 2.]
        y = [4., 0., 8.]
        q = [3., 3., 3.]
        w = np.array([[.75, 0.], [.25, 0.], [0., 1.]])
        v = Problem(x, y, q, w, np.zeros(3, int), 0.).solve()
        # A constant four saves .5 and 1. on the two means, respectively.
        self.assertAlmostEqual(v.lower, -.5)
        np.testing.assert_allclose(v.f, 4.)
        np.testing.assert_allclose(v.delta, [-.5, -1.])

    def test_any_dual_support(self):
        rng = np.random.default_rng(2001)
        for k in (0., .8, 2., np.inf):
            for i in range(24):
                n = 37
                x = np.sort(rng.integers(0, 14, n))
                y = rng.normal(size=n)
                w = rng.random(n)
                f, p = fit(x, y, w, k)
                value = w@abs(f-y)
                self.assertAlmostEqual(value, dual(x, y, w, k, p))
                r = rng.uniform(-1., 1., size=n)*w
                self.assertLessEqual(dual(x, y, w, k, r), value+1.e-10)

    def test_zero_and_degenerate(self):
        for k in (0., np.inf, 1.):
            for n in (1, 8):
                x = np.zeros(n)
                y = np.ones(n)
                f, p = fit(x, y, x, k)
                np.testing.assert_array_equal(f, y)
                np.testing.assert_array_equal(p, x)
                u = Problem(x, y, y, np.full((n, 2), 1./n), x.astype(int), k).solve()
                self.assertAlmostEqual(u.upper, 0.)
                self.assertEqual(u.status, "inconclusive")

    def test_reject(self):
        for args in [([1., 0.], [2., 3.], [1., 2.]), ([0.], [1.], [-1.]),
                     ([np.nan], [1.], [1.]), ([0.], [1.], [1.], -1.)]:
            with self.assertRaises(ValueError):
                fit(*args)

    def test_panel(self):
        rng = np.random.default_rng(201)
        n = 180
        y, w = rng.normal(size=n), rng.random(n)
        q = rng.normal(size=(n, 3))
        group = np.arange(n) % 5
        bank = {s: rng.normal(size=q.shape) for s in sorted({s for _, s, _ in menu()})}
        with tempfile.TemporaryDirectory() as dest, redirect_stdout(io.StringIO()):
            evaluate((bank, q, y, group, w, np.arange(n)//2, None), "case", "pilot",
                     .6, "demo", Path(dest))
            df = pd.read_csv(Path(dest)/"demo_frontier.csv")
            self.assertEqual(len(df), 30)
            self.assertTrue(df.resolved.all())
            self.assertTrue((df.loc[df.score == "P58", "lower"] <= 1.e-9).all())
