import unittest

import numpy as np
from scipy.optimize import linprog

from experiments.menu_geometry import Menu


class TestMenuGeometry(unittest.TestCase):
    def test_extremes_identification_convex_order(self):
        rng = np.random.default_rng(171)
        for d in range(3, 9):
            x = np.cumsum(rng.uniform(.2, 3., size=d))
            cuts = [-1., x[0], x[1], x[1], x[1]+.05, x[-1], x[-1]+1.]
            a = Menu(np.r_[x[::-1], x[0]], cuts)
            y = np.r_[-1.e8, rng.uniform(-1., x[-1]+2., size=100), x, cuts, 1.e8]
            b = a.encode(y)
            w = rng.dirichlet(np.ones(len(y)))
            p = np.einsum("i,ij->j", w, b)
            g = np.zeros((len(y), a.s, d-1))
            g[np.arange(len(y)), np.searchsorted(a.t, y, side="right")] = a.gain(y)
            np.testing.assert_allclose(g, np.einsum("ij,jkl->ikl", b, a.vertices),
                                       atol=1.e-12)
            h = np.einsum("i,ijk->jk", w, g)
            np.testing.assert_allclose(a.identify(h), p, atol=1.e-10)
            matrix = a.vertices.reshape(len(p), -1)
            self.assertEqual(np.linalg.matrix_rank(np.c_[matrix, np.ones(len(p))]), len(p))
            diff = (g-h).reshape(len(y), -1)
            gap = a.covariance(p)-np.einsum("i,ij,ik->jk", w, diff, diff)
            self.assertGreater(np.linalg.eigvalsh(gap).min(), -1.e-11)
            q = np.zeros_like(p)
            q[p > 0.] = rng.dirichlet(np.ones(np.sum(p > 0.)))
            bet = a.bet(p, q, y)
            self.assertAlmostEqual(w@bet, 1.)

    def test_two_or_one_action(self):
        a = Menu([0., 2.], [1.])
        p = a.encode([.5, 1.5]).mean(0)
        q = np.array([.25, .75])@a.encode([0., 4./3.])
        self.assertGreater(np.max(np.abs(p-q)), .1)
        h = a.moments(p)
        np.testing.assert_allclose(a.moments(q), h)
        with self.assertRaisesRegex(ValueError, "not identified"):
            a.identify(h)
        np.testing.assert_allclose(a.identify(h, [.25, .75]), q, atol=1.e-15)
        b = Menu([0., 1.], [-1., 0., 1., 2.])
        p = b.encode([-.1, .2, 1.5, 8.]).mean(0)
        np.testing.assert_allclose(b.identify(b.moments(p)), p)
        c = Menu([1., 1.], [1.])
        p = c.encode([0., 1.]).mean(0)
        np.testing.assert_array_equal(c.identify(c.moments(p), p), p)
        with self.assertRaises(ValueError):
            c.identify(c.moments(p))

    def test_face_endpoint_and_incoherence(self):
        a = Menu([0., 2., 3.], [1., 3.])
        p = a.encode([1., 2., 3.]).mean(0)
        np.testing.assert_allclose(a.identify(a.moments(p)), p, atol=1.e-15)
        values = a.bet(p, p, [.99, 1., 1.2, 2.1, 3.])
        np.testing.assert_allclose(values, [np.inf, 1., 1., np.inf, 1.])
        phantom = a.excluded.astype(float)/a.excluded.sum()
        h = a.moments(phantom)
        np.testing.assert_allclose(a.identify(h, closure=True), phantom)
        with self.assertRaisesRegex(ValueError, "Excluded"):
            a.identify(h)
        with self.assertRaises(ValueError):
            a.identify(h+1.)
        with self.assertRaises(ValueError):
            a.bet(p, phantom, [0.])
        with self.assertRaises(ValueError):
            a.bounds(p, 4., 0.)
        with self.assertRaises(ValueError):
            a.bounds(p, 2., 1.)

    def test_linear_program_with_multiple_cutoffs(self):
        # Solve an independent atomic moment problem in the closure. Include
        # every action, the two one-sided copies of a cutoff and the query.
        a = Menu([0., 2., 2.5, 6.], [-2., .5, 1., 3.5, 8.])
        p = np.arange(1., len(a.knots)+1)
        p /= p.sum()
        h = a.moments(p)
        mat = a.vertices.reshape(len(p), -1)
        for z in [0., .25, 1., 1.001, 2., 2.2, 3.8, 6.]:
            samples = np.r_[np.linspace(0., 6., 42), z]
            b = a.encode(samples)
            g = np.einsum("ij,jk->ik", b, mat)
            constraints = np.c_[np.r_[mat, g], np.ones(len(p)+len(samples))].T
            vals = np.r_[a.knots, samples]
            objective = np.abs(vals-z)-np.abs(vals-2.)
            lo, hi = a.bounds(p, z, 2.)
            for sign, bound in [(1., lo), (-1., hi)]:
                result = linprog(sign*objective, A_eq=constraints,
                                 b_eq=np.r_[h.ravel(), 1.], method="highs")
                self.assertTrue(result.success)
                self.assertAlmostEqual(result.fun*sign, bound.sum(), places=9)
