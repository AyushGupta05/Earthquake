import unittest

import numpy as np
from scipy.optimize import linprog

from experiments.stratified_oracle import populations, solve


def direct(x, y, q, w, groups, offset):
    """Slow direct LP with a separate error variable per observation."""
    _, g = np.unique(groups, return_inverse=True)
    r, n, m = g.max()+1, len(y), x.shape[1]
    size = r*(m+1)+n+1
    errors = r*(m+1)
    c = np.zeros(size)
    c[-1] = 1.
    eq = np.zeros((r, size))
    bounds = [(0., None)]*size
    for a in range(r):
        k = a*(m+1)
        eq[a, k:k+m] = 1.
        bounds[k+m] = (None, None) if offset else (0., 0.)
    bounds[-1] = (None, None)
    mat, b = [], []
    for i in range(n):
        k = g[i]*(m+1)
        for sign in (-1., 1.):
            z = np.zeros(size)
            z[k:k+m], z[k+m] = sign*x[i], sign
            z[errors+i] = -1.
            mat.append(z)
            b.append(sign*y[i])
    for row in w.T:
        z = np.zeros(size)
        z[errors:-1], z[-1] = row, -1.
        mat.append(z)
        b.append(np.sum(abs(q-y)*row))
    fit = linprog(c, A_ub=mat, b_ub=b, A_eq=eq, b_eq=np.ones(r), bounds=bounds)
    assert fit.success
    return fit.fun


class OracleTests(unittest.TestCase):
    def test_primal_and_dual_against_full_lp(self):
        gen = np.random.default_rng(118)
        for k in (1, 2, 4):
            for m in (1, 3, 5):
                n = 20
                y = gen.normal(size=n)
                y[0] = 3.
                y[1:] = np.minimum(y[1:], 1.)
                x = gen.normal(size=(n, m))
                cost = gen.uniform(size=n)
                q = gen.normal(size=n)
                g = np.arange(n) % k
                for offset in (True, False):
                    w = populations(y, 2., cost, low=k == 2)
                    exact = direct(x, y, q, w, g, offset)
                    fit = solve(x, y, q, w, g, offset, tol=1.e-7)
                    self.assertLessEqual(fit.lower, exact+1.e-8)
                    self.assertGreaterEqual(fit.upper, exact-1.e-8)
                    self.assertLess(fit.upper-fit.lower, 1.e-6)
                    a = fit.blend[g]
                    p = np.sum(x*a[:, :-1], axis=1)+a[:, -1]
                    d = np.sum(w*(abs(p-y)-abs(q-y))[:, None], axis=0)
                    np.testing.assert_allclose(d, fit.deltas, atol=1.e-11)
                    np.testing.assert_allclose(a[:, :-1].sum(axis=1), 1.)
                    self.assertTrue((a[:, :-1] >= 0.).all())
                    # Rebuild the supporting lower bound from its saved atoms.
                    grad = np.zeros((k, m+1))
                    mass = np.zeros((k, 2))
                    for i, j, alpha, _, v in fit.supports:
                        mass[i, j] += alpha
                        grad[i] += v*alpha*fit.price[j]
                    np.testing.assert_allclose(mass[:, fit.price > 0.], 1.)
                    shift = np.array([abs((x-y[:, None])[g == i]).max() for i in range(k)])
                    bound = sum(grad[:, :-1].min(axis=1)-abs(grad[:, -1])*shift*offset)
                    bound -= np.sum(fit.price*w*abs(q-y)[:, None])
                    self.assertAlmostEqual(bound, fit.lower, places=9)

    def test_known_blend(self):
        gen = np.random.default_rng(180)
        n = 200
        x = gen.normal(size=(n, 2))
        y = gen.normal(size=n)
        g = np.arange(n) % 3
        choices = np.array([[.1, .9], [.7, .3], [.5, .5]])
        q = (x*choices[g]).sum(axis=1)
        weights = populations(y, .5, np.ones(n))
        fit = solve(x, y, q, weights, g, False, initial=choices)
        self.assertLessEqual(fit.upper, 1.e-12)
        fit = solve(x, y, q, weights, g, False)
        self.assertLessEqual(fit.lower, 1.e-10)

    def test_constant_columns_and_population_weights(self):
        y = np.array([0., 1., 3., 5.])
        e = np.array([2, 2, 3, 3])
        w = populations(y, 2., [1., 3., 2., 2.], events=e)
        np.testing.assert_allclose(w, [[.125, 0.], [.375, 0.], [.25, .5], [.25, .5]])
        x = np.full((4, 2), 2.)
        g = np.zeros(4, dtype=int)
        self.assertEqual(solve(x, y, y, w, g).status, "separated")
        self.assertEqual(solve(x, y, x[:, 0], w, g, False).status, "inconclusive")
        self.assertEqual(solve(x, y, y+5., w, g).status, "beaten")

    def test_early_stop(self):
        g = np.array([1, 2, 1])
        y = np.arange(3.)
        x = np.array([[1., 0.], [2., 3.], [0., 1.]])
        w = populations(y, 1., [.2, .1, .3])
        exact = direct(x, y, y, w, g, True)
        out = solve(x, y, y, w, g, True, max_steps=1)
        self.assertLessEqual(out.lower, exact+1.e-10)
        self.assertGreaterEqual(out.upper, exact-1.e-10)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            populations([1., 2.], 4., [1., 1.])
        with self.assertRaises(ValueError):
            solve([[1.]], [0.], [0.], [[.2]], [0])
        with self.assertRaises(ValueError):
            populations([1., 2.], 1., [1., -1.])
