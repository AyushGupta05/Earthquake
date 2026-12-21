from itertools import product
from unittest import TestCase

import numpy as np
from scipy.optimize import minimize

from experiments.origin import adjust, count_radius, adaptive_radius, bound_scale, serial


class ProjectionTest(TestCase):
    def properties(self, x, r):
        sol = adjust(x, r)
        y = sol.values
        np.testing.assert_allclose(y.mean(0), x.mean(0), atol=4.e-14)
        self.assertTrue(np.all(np.linalg.norm(y-x, axis=1) <= r+1.e-12))
        a = sol.weights
        self.assertTrue(np.all((a >= 0.) & (a <= 1.)))
        matrix = np.diag(1.-a)
        if a.sum():
            matrix += np.outer(a, a)/a.sum()
        np.testing.assert_allclose(matrix.sum(1), 1., atol=4.e-14)
        np.testing.assert_allclose(matrix@x, y, atol=4.e-14)
        # Simultaneous improvement of every linear contrast.
        self.assertGreaterEqual(np.linalg.eigvalsh(x.T@x-y.T@y).min(), -1.e-10)
        self.assertLessEqual(sol.gap, 2.1e-12*x.var(0).sum())
        self.assertGreaterEqual(sol.gap, 0.)
        self.assertAlmostEqual(sol.objective, y.var(0).sum(), places=11)
        return y

    def test_mean_bias_if_center_is_path_average(self):
        x = np.array([[0.], [0.], [3.]])
        y = self.properties(x, 1.)
        np.testing.assert_allclose(y.ravel(), [.5, .5, 2.])
        direct = x-np.clip(x-x.mean(0), -1., 1.)
        self.assertAlmostEqual(direct.mean(), 4./3.)

    def test_independent_quadratic_program(self):
        rng = np.random.default_rng(162)
        for n, k in ((3, 2), (5, 1), (7, 3), (9, 4)):
            x = rng.standard_normal((n, k))
            r = rng.uniform(.1, 1.4, n)
            y = self.properties(x, r)
            def equality(v):
                return (v.reshape(n, k)-x).sum(0)
            def inside(v):
                return r**2-((v.reshape(n, k)-x)**2).sum(1)
            ref = minimize(lambda v: np.square(v).sum(), x.ravel(),
                           jac=lambda v: 2.*v, method="SLSQP",
                           constraints=[dict(type="eq", fun=equality),
                                        dict(type="ineq", fun=inside)],
                           options={"ftol": 1.e-11, "maxiter": 500})
            self.assertTrue(ref.success, ref.message)
            self.assertAlmostEqual(np.square(y).sum(), ref.fun, places=8)
            np.testing.assert_allclose(y, ref.x.reshape(n, k), atol=8.e-6)

    def test_path_symmetries_and_degenerate_locations(self):
        rng = np.random.default_rng(163)
        x = rng.normal(size=(14, 5))
        for r in (np.array([0., .01, 1., np.inf, 0., .3, 2.]*2), np.full(14, 1.)):
            y = self.properties(x, r)
            perm = rng.permutation(14)
            rot = np.linalg.qr(rng.normal(size=(5, 5)))[0]
            other = adjust(13.+7.*(x[perm]@rot), 7.*r[perm]).values
            np.testing.assert_allclose(other, 13.+7.*(y[perm]@rot), atol=3.e-9)
        np.testing.assert_allclose(self.properties(x, 0.), x, atol=1.e-14)
        np.testing.assert_allclose(self.properties(x, np.inf),
                                   np.broadcast_to(x.mean(0), x.shape), atol=1.e-14)
        np.testing.assert_array_equal(self.properties(x[:1], .3), x[:1])
        constant = np.ones((7, 2))
        np.testing.assert_array_equal(self.properties(constant, .3), constant)
        # Nonunique multiplier, uniquely determined table.
        pair = np.array([[0., 0.], [12., 0.]])
        np.testing.assert_allclose(self.properties(pair, 1.), [[1., 0.], [11., 0.]])

    def test_nearly_collinear_and_extreme_scales(self):
        x = np.array([[1., 0.], [-1., 1.e-8], [1., 2.e-8], [-1., 0.]])
        r = np.array([.12, .06, .06, .12001])
        y = self.properties(x, r)
        for factor in (1.e-80, 1.e80):
            np.testing.assert_allclose(adjust(x*factor, r*factor).values/factor,
                                       y, atol=1.e-9)

    def test_invalid(self):
        for x, r in (([], 0.), ([[0.]], -1.), ([[2.]], np.nan),
                     ([[np.nan]], 0.), ([[0.]], [1., 2.])):
            with self.assertRaises(ValueError):
                adjust(x, r)
        with self.assertRaises(ArithmeticError):
            adjust([[0.], [0.], [3.]], 1., maximum=1)


class RadiusTest(TestCase):
    def test_upper_confidence_root(self):
        for n, b, length in product((2, 3, 25, 10000), (1., 4., 6.), (1, 2, 8, 64, 5000)):
            s = np.linspace(0., n+1., 101)
            u = bound_scale(s, n, b, length)
            self.assertTrue(np.all(u <= n))
            self.assertTrue(np.all(np.diff(u) >= 0.))
            self.assertTrue(np.all(u >= np.minimum(s, n)))
            f = u-2.*np.sqrt(b*u*np.log(np.minimum(1.+u, length)))-s
            self.assertLessEqual(f.max(), 2.e-10)
            np.testing.assert_allclose(f[u < n], 0., atol=2.e-10)

    def test_known_radii(self):
        self.assertEqual(count_radius(0, 24, 2., 8), 0.)
        self.assertAlmostEqual(count_radius(1, 24, 2., 8), (1.+np.sqrt(2.*np.log(2.)))/12.)
        self.assertEqual(adaptive_radius(1., 31, 2., 1), 0.)
        r = adaptive_radius(np.arange(101), 100, 2., 16)
        q = adaptive_radius(np.arange(101), 100, 2., 16, True)
        self.assertTrue(np.all((q >= r) & (r >= 0.)))
        for f, args in ((count_radius, (4, 3, 1., 8)), (count_radius, (1.5, 3, 1., 8)),
                        (adaptive_radius, (-1., 32, 1., 8)), (adaptive_radius, (0., 1, 1., 8, True)),
                        (adaptive_radius, (1., 32, 1., 0))):
            with self.assertRaises(ValueError):
                f(*args)

    def test_reverse_kernel_orientation(self):
        self.assertEqual(serial(0, 1, 5, lambda x: x+1, lambda x: x-1), [-1, 0, 1, 2, 3])
        self.assertEqual(serial(0, 3, 4, lambda x: 1-x), [1, 0, 1, 0])
        self.assertEqual(serial(2, 0, 1, lambda x: None), [2])
        with self.assertRaises(ValueError):
            serial(0, -1, 3, lambda x: 0)
