import unittest

import numpy as np
from scipy.optimize import linprog

from experiments import blend_bound as opt, blend_audit as audit
from experiments.paired_shortfall import Tail


def full_abs(r, weights, target):
    n, m = r.shape
    # One epigraph variable per absolute error, plus one for the maximum ratio.
    a = np.vstack((np.c_[r, -np.eye(n), np.zeros(n)], np.c_[-r, -np.eye(n), np.zeros(n)],
                   np.c_[np.zeros((len(target), m)), weights, -target]))
    fit = linprog(np.r_[np.zeros(m+n), 1.], A_ub=a, b_ub=np.zeros(len(a)),
                  A_eq=np.r_[np.ones(m), np.zeros(n+1)][None, :], b_eq=[1.])
    if not fit.success:
        raise ArithmeticError(fit.message)
    return fit.fun


def full_tail(r, v):
    n, m = r.shape
    a = np.vstack((np.c_[r, -np.ones(n), -np.eye(n)], np.c_[-r, -np.ones(n), -np.eye(n)]))
    fit = linprog(np.r_[np.zeros(m), 1., v], A_ub=a, b_ub=np.zeros(len(a)),
                  A_eq=np.r_[np.ones(m), np.zeros(n+1)][None, :], b_eq=[1.])
    if not fit.success:
        raise ArithmeticError(fit.message)
    return fit.fun


class BlendTests(unittest.TestCase):
    def test_uniform_sequence_mass(self):
        z = opt.weights([2, 7, 2, 2])
        np.testing.assert_allclose(z.T, [[.25]*4, [1/6, .5, 1/6, 1/6]])

    def test_uniform_ties(self):
        y = np.array([1., -1., -1., 1., 1., 0.])
        r = np.column_stack((y, y))
        x = np.array([.23, .77])
        w = np.full(len(y), .4)
        np.testing.assert_allclose(opt.top_cut(r, w, x), [1., 1.])
        a = opt.tail(r, w[:, None], np.ones(1))
        self.assertAlmostEqual(a.low, 1.)
        self.assertAlmostEqual(a.high, 1.)
        high = np.ones(len(y), bool)
        z = opt.all_high(r, high, [5./6]*2)
        self.assertAlmostEqual(z.low, 1.)
        self.assertAlmostEqual(z.high, 1.)

    def test_exact_zero_by_blending(self):
        r = np.array([[1., -2.], [-.5, 1.]])
        high = np.array([True, False])
        for sol in (opt.tail(r, opt.weights([1, 2]), [100., 0.]),
                    opt.all_high(r, high, [1., 1.])):
            self.assertAlmostEqual(sol.high, 0.)
            self.assertAlmostEqual(sol.low, 0.)
            np.testing.assert_allclose(sol.weights, [2./3, 1./3])

    def test_reject_invalid(self):
        with self.assertRaises(ValueError):
            opt.minimize(0, None)
        with self.assertRaises(ValueError):
            opt.simplex([np.nan])
        with self.assertRaises(ValueError):
            opt.all_high(np.ones((3, 2)), np.zeros(3, bool), (1., 1.))
        with self.assertRaises(ValueError):
            opt.top_cut(np.zeros((2, 2)), np.ones(2)*.1, np.ones(2))
        with self.assertRaises(ValueError):
            opt.weights([])

    def test_independent_programs(self):
        rng = np.random.default_rng(254)
        for i in range(96):
            n, m = rng.integers(4, 30), rng.integers(1, 8)
            r = rng.normal(size=(n, m))
            if i % 3 == 0:
                r = np.round(r, 1)
            hi = rng.random(n) > .6
            hi[-1] = True
            weights = np.array([np.ones(n)/n, hi/hi.sum()])
            target = np.array([.4, 1.5])
            best = opt.all_high(r, hi, target, tol=1.e-7)
            actual = full_abs(r, weights, target)
            self.assertLessEqual(best.low, actual+1.e-7)
            self.assertGreaterEqual(best.high, actual-1.e-7)
            self.assertLess(best.gap, 1.1e-7)
            w = opt.weights(rng.integers(0, 4, size=n))
            p = rng.choice([.01, .05, .2, .5, 1.])
            lam = rng.dirichlet([1., 1.])/p
            keep = opt.prune(r, w, p)
            best = opt.tail(r[keep], w[keep], lam, tol=1.e-7)
            actual = full_tail(r, np.einsum('ij,j->i', w, lam))
            self.assertLessEqual(best.low, actual+1.e-7)
            self.assertGreaterEqual(best.high, actual-1.e-7)
            self.assertLess(best.gap, 1.1e-7)
            witness = Tail.fit(abs(np.einsum('ij,j->i', r, best.weights)), np.einsum('ij,j->i', w, lam)).mean(p)
            self.assertAlmostEqual(best.high, witness, places=7)

    def test_bounds_at_limit(self):
        r = np.array([[1., -.5], [.8, .4], [.5, -.7]])
        high = np.array([True, True, False])
        sol = opt.all_high(r, high, [1., 1.], limit=1)
        score = full_abs(r, np.array([np.ones(3)/3., high/2.]), np.ones(2))
        self.assertLessEqual(sol.low, score+1.e-12)
        self.assertGreaterEqual(sol.high, score-1.e-12)

    def test_whole_audit(self):
        rng = np.random.default_rng(254)
        r = rng.normal(size=(150, len(audit.FULL)))
        error = abs(rng.normal(size=len(r)))
        w = opt.weights(rng.integers(0, 18, size=len(r)))
        controls, sizes, small = audit.audits(error, w, r)
        for names in (audit.BASE, audit.FULL):
            tab = audit.solve(r[:, :len(names)], w, small, names)
            result = list(audit.summarize(controls, sizes, tab, names))
            self.assertEqual(len(result), 2)
            for z in result:
                self.assertGreaterEqual(z["low"], z["individual"]-1.e-7)
                self.assertLessEqual(z["upper"]-z["low"], .00101)
                use = np.array([z["weight_"+k] for k in names])
                weights = np.einsum("ij,j->i", w, [1.-z["sequence"], z["sequence"]])
                gap = (Tail.fit(error, weights).mean(z["p"])
                       -Tail.fit(abs(np.einsum("ij,j->i", r[:, :len(names)], use)), weights).mean(z["p"]))
                self.assertAlmostEqual(z["low"], gap, places=7)


if __name__ == "__main__":
    unittest.main()
