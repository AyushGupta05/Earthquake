"""P192. Geometry, signs, scalar utility, row independence and small LPs."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from experiments import strata as st
from experiments import strata_checks as check
from experiments import strata_solver
from experiments.strata_solver import solve, common, tangent


class StratumTests(unittest.TestCase):
    def test_retry_unreduced_constraints(self):
        q, t, y, w = check.example()
        g = check.gains(q, t, y, w)
        oracle = st.Oracle(q, t, w)
        scipy_lp = strata_solver.linprog
        expected = solve(oracle, g)
        calls = []

        def reject_reduction(*args, **kwargs):
            calls.append(kwargs["options"]["presolve"])
            if calls[-1]:
                return SimpleNamespace(success=False, message="infeasible")
            return scipy_lp(*args, **kwargs)

        with patch.object(strata_solver, "linprog", side_effect=reject_reduction):
            answer = solve(oracle, g)
        self.assertEqual(calls[:3], [True, True, False])
        self.assertAlmostEqual(answer.lower, expected.lower)
        self.assertLess(answer.gap, 1.e-6)
        with patch.object(strata_solver, "linprog",
                          return_value=SimpleNamespace(success=False, message="infeasible")):
            with self.assertRaises(ArithmeticError):
                solve(oracle, g)

    def test_separation(self):
        q, t, y, w = check.example()
        g = check.gains(q, t, y, w)
        np.testing.assert_allclose(g, [[0., .35, -1.7], [0., -.1, .1]])
        oracle = st.Oracle(q, t, w)
        self.assertEqual(solve(oracle, g, "common").lower, 0.)
        win = solve(oracle, g, relative=1.e-6)
        z = win.result
        np.testing.assert_allclose([z.all_gain, z.high_gain], [.35, .1])
        pred = st.issue(q, t, z.lotteries, z.share)[:, 0]
        np.testing.assert_allclose(pred, y)
        np.testing.assert_allclose(oracle.measure(z, g), [.35, .1])
        self.assertLess(win.gap, 1.e-6)

    def test_support(self):
        q, t, y, w = check.example(12)
        res = solve(st.Oracle(q, t, w), check.gains(q, t, y, w))
        self.assertLess(res.gap, 1.e-5)
        np.testing.assert_allclose(res.result.lotteries[0, 1:-1], 1./12., atol=1.e-10)
        np.testing.assert_allclose(res.result.lotteries[2, -1], 1.)

    def test_reconstruction(self):
        rng = np.random.default_rng(551)
        for _, m, _, q, t, y, w in check.small_cases():
            oracle = st.Oracle(q, t, w)
            g = check.gains(q, t, y, w)
            for _ in range(4):
                p = rng.dirichlet(np.ones(m), 3)
                shape = oracle.evaluate(p, g)
                s = rng.random()
                val = st.issue(q, t, p, s)
                np.testing.assert_allclose(val, np.vstack([st.issue(row[None], t, p, s)
                                                           for row in q]), atol=1.e-14, rtol=0.)
                self.assertTrue((val >= q.min(1, keepdims=True)-1.e-12).all())
                self.assertTrue((val <= q.max(1, keepdims=True)+1.e-12).all())
                costs = [check.charge(row, t, p, z) for row, z in zip(q, val[:, 0])]
                np.testing.assert_allclose(np.average(costs, axis=0, weights=w),
                    [shape.charge+s*shape.distance, (1.-s)*shape.distance], atol=1.e-12)
                pred = np.column_stack([q[:, 0], val[:, 0]])
                actual = check.gains(pred, t, y, w)[:, 1]
                self.assertGreaterEqual(actual[0], shape.ordinary-s*shape.distance-1.e-12)
                self.assertGreaterEqual(actual[1], shape.high-(1.-s)*shape.distance-1.e-12)

    def test_strictly_negative_charge(self):
        q = np.array([[-1., 1.]])
        p = np.eye(2)[[1, 0, 0]]
        a = st.Oracle(q, 0., [1.]).evaluate(p, np.zeros((2, 2)))
        self.assertEqual(a.charge, -1.)
        self.assertEqual(a.distance, 0.)

    def test_planes(self):
        rng = np.random.default_rng(31)
        for n, m, _, q, t, _, w in check.small_cases():
            oracle = st.Oracle(q, t, w)
            g = rng.normal(size=(2, m))
            g[:, 0] = 0.
            for p in (rng.dirichlet(np.ones(m), 3), np.eye(m)[[1, 1, 1]],
                      np.eye(m)[[2, 0, 1]], np.eye(m)[[0, 1, 2]]):
                a = oracle.evaluate(p, g)
                for other in (p, rng.dirichlet(np.ones(m), 3), np.eye(m)[[2, 2, 2]]):
                    b = oracle.evaluate(other, g)
                    d = np.array([(a.ordinary_plane*other).sum()-b.ordinary,
                        (a.sum_plane*other).sum()-(b.ordinary+b.high-b.distance)])
                    self.assertGreaterEqual(d.min(), -1.e-11)
                    if other is p:
                        np.testing.assert_allclose(d, 0., atol=1.e-12)

    def test_scalar(self):
        p = np.ones((3, 1))
        self.assertIsNone(st.frontier(p, 1., .2, 0., 2.))
        self.assertIsNone(st.frontier(p, -1., .1, 0., 0.))
        for a, b, d, s in ((2., 1., 0., 2./3.), (1., 3., 1.e-14, 0.),
                           (4., 1., 1.e-14, 1.), (0., 0., 0., 0.),
                           (1., 1., 1., 1./3.), (1., .5, 1.5, 2./3.)):
            res = st.frontier(p, a, b, -.2, d)
            self.assertAlmostEqual(res.share, s)
            for x in np.linspace(0., 1., 101):
                obj = max(0., a-d*x)**2*max(0., b-d*(1.-x))
                self.assertLessEqual(obj, res.utility([1., 1.])**3+1.e-11)
                self.assertGreaterEqual(tangent(1., max(x, .001)) @ np.array([a, b]),
                                        (a*a*b)**(1./3.)-1.e-12)

    def test_rearrange(self):
        q, t, y, w = check.example()
        g = check.gains(q, t, y, w)
        res = solve(st.Oracle(q, t, w), g)
        for k in (1., .001, 120.):
            idx = [1, 0, 0]
            q2 = k*q[idx][:, [0, 2, 1]]+5.
            y2 = k*y[idx]+5.
            t2, w2 = k*t+5., np.array([2., 9., 9.])
            val = solve(st.Oracle(q2, t2, w2), check.gains(q2, t2, y2, w2))
            self.assertAlmostEqual(res.lower, val.lower, places=9)
            np.testing.assert_allclose(val.result.lotteries[:, [0, 2, 1]],
                                       res.result.lotteries, atol=1.e-9)

    def test_inactive(self):
        q, t, y, w = check.example()
        g = check.gains(q, 5., y, w)
        a = st.Oracle(q, 5., w)
        r = solve(a, g)
        self.assertEqual(r.reason, "no_positive_high")
        self.assertTrue(r.result.incumbent)
        self.assertEqual(r.result.all_gain, max(g[0]))
        self.assertFalse(common(g, (2, 2, 0.)).incumbent)
        r = solve(st.Oracle(np.ones((2, 1)), 1., w), np.zeros((2, 1)))
        self.assertEqual(r.lower, r.upper)

    def test_bounds(self):
        _, _, _, q, t, y, w = next(check.small_cases())
        g = check.gains(q, t, y, w)
        oracle = st.Oracle(q, t, w)
        for family in st.ROLES:
            a = solve(oracle, g, family, max_steps=1)
            b = solve(oracle, g, family, relative=1.e-6)
            self.assertGreaterEqual(b.lower, a.lower)
            self.assertLessEqual(b.upper, a.upper+1.e-9)
            lo, hi = check.independent(q, t, w, g, family, b.scales, 15)
            self.assertLessEqual(b.lower, hi+1.e-8)
            self.assertGreaterEqual(b.upper, lo-1.e-8)
            z = st.issue(q, t, b.result.lotteries, b.result.share)[:, 0]
            for end in (0, 1):
                claim = [b.result.all_gain, b.result.high_gain][end]
                val, dual = check.signed(q, t, w, g, z, end)
                self.assertAlmostEqual(val, dual)
                self.assertGreaterEqual(val, claim-1.e-8)

    def test_bad_inputs(self):
        q, t, y, w = check.example()
        g = check.gains(q, t, y, w)
        a = st.Oracle(q, t, w)
        for bad in (q.ravel(), np.array([[np.nan]]), np.empty((1, 0))):
            with self.assertRaises(ValueError):
                st.design(bad, t)
        for bad in ([-1, 1], [0., 0.], [0., np.nan], w[:1]):
            with self.assertRaises(ValueError):
                st.Oracle(q, t, bad)
        for bad in (np.ones_like(g), g.ravel(), g+np.nan):
            with self.assertRaises(ValueError):
                solve(a, bad)
        for opts in ({"family":"four"}, {"relative":1.}, {"max_steps":0}):
            with self.assertRaises(ValueError):
                solve(a, g, **opts)
        with self.assertRaises(ValueError):
            st.issue(q, t, np.ones((3, 3)), .5)
        with self.assertRaises(ValueError):
            st.issue(q, t, np.eye(3), -1.)


if __name__ == "__main__":
    unittest.main()
