import itertools
import unittest

import numpy as np

from experiments.restart import inputs, radius, trace, RULES
from experiments.restart_core import scan, menu_variance
from experiments.menu_geometry import Menu
from experiments.projection import UniformBins
from experiments.exchange_numeric import posterior


class TestRestart(unittest.TestCase):
    def test_all_rules_and_permutations(self):
        rng = np.random.default_rng(170)
        for n in [1, 5, 100, 257]:
            y = rng.normal(size=(n, 4))
            y /= np.linalg.norm(y, axis=1, keepdims=True)+.01
            y[:n//3] = 0.
            h = np.full_like(y, -.49)
            v = rng.uniform(.001, .05, size=(n, 4))
            v[0] = 0.
            orders = np.stack([rng.permutation(n) for _ in range(4)])
            total, diag = scan(y, h, v, orders)
            for row, ix in enumerate(orders):
                for j, rule in enumerate(RULES):
                    z = trace(y[ix], h[ix], v[ix], rule)
                    np.testing.assert_allclose(total[row, j], z.total, atol=1.e-11)
                    np.testing.assert_allclose(diag[row, j], z.stats(), atol=1.e-11)
                    np.testing.assert_allclose(z.total, y.sum(0)-z.path[-1], atol=1.e-11)

    def test_guard_and_reactivation(self):
        y = np.ones((2048, 1))
        h = np.zeros_like(y)
        v = np.ones((len(y), 4))
        out, stats = scan(y, h, v, np.arange(len(y))[None])
        for rule in ["adaptive", "fixed", "root"]:
            j = RULES.index(rule)
            a = trace(y, h, v, rule)
            b = trace(y, h, v, rule, permanent=True)
            self.assertGreater(a.stats()[2], 5)
            self.assertGreater(a.forced.sum(), 0)
            self.assertLess(a.forced.sum(), b.forced.sum())
            self.assertEqual(a.energy[-1], len(y))
            self.assertEqual(out[0, j, 0], a.total[0])
            np.testing.assert_allclose(stats[0, j], a.stats())
        self.assertLessEqual(a.path[-1, 0], 2.+np.sqrt(len(y)))

    def test_radius(self):
        for eta in (.01, .5, 1.):
            for adaptive in (True, False):
                n = 10_000
                v = np.linspace(.001, n, 1001)
                h = (np.log(12./eta)+np.log1p(v)+2.*np.log1p(np.log1p(v))
                     if adaptive else np.full_like(v, np.log(3./eta)))
                for s in [0., 10., 100., 9_000., 10_000.]:
                    r = radius(s, n, eta, adaptive)
                    ok = v-np.sqrt(2.*v*h) <= s
                    q = np.sqrt(2.*v*h)+2.*h/3.
                    self.assertGreaterEqual(r+1.e-10, q[ok].max())
                    if not ok.all():
                        self.assertLess(r, q[~ok].min())

    def test_covariance_and_information_before_update(self):
        # Exact four nonidentical two-point laws with a common null direction.
        plus = np.array([[.9, 0., 0.], [0., .7, 0.], [-.7, .6, 0.], [.3, .7, 0.]])
        p = np.array([.1, .4, .6, .25])
        h = p[:, None]*plus
        cov = np.einsum("i,ij,ik->ijk", p*(1.-p), plus, plus)
        v = np.broadcast_to(np.trace(cov, axis1=1, axis2=2)[:, None], (4, 4))
        perms = np.array(list(itertools.permutations(range(4))))
        risk = np.zeros((3, 3))
        expected = np.zeros_like(risk)
        mean, wrong = np.zeros(3), np.zeros(3)
        for law in itertools.product((0, 1), repeat=4):
            y = np.array(law)[:, None]*plus
            prob = np.prod(np.where(law, p, 1.-p))/len(perms)
            for ix in perms:
                a = trace(y[ix], h[ix], v[ix])
                b = trace(y[ix], h[ix], v[ix], include_current=True)
                delta = a.total-h.sum(0)
                mean += prob*delta
                wrong += prob*(b.total-h.sum(0))
                risk += prob*np.outer(delta, delta)
                expected += prob*np.einsum("i,ijk->jk", a.weights**2, cov[ix])
        np.testing.assert_allclose(risk, expected, atol=1.e-14)
        np.testing.assert_allclose(mean, 0., atol=1.e-14)
        self.assertGreater(np.linalg.norm(wrong), .01)
        self.assertGreater(np.linalg.eigvalsh(.25*cov.sum(0)-risk).min(), -1.e-14)
        self.assertGreater(np.trace(risk), .01)

    def test_invalid_and_ties(self):
        v, y = np.zeros((3, 4)), np.zeros((3, 1))
        with self.assertRaises(ValueError):
            inputs(y+1.01, y, v)
        with self.assertRaises(ValueError):
            inputs(y, y, v-1.)
        with self.assertRaises(ValueError):
            scan(y, y, v, [[0, 1, 1]])
        with self.assertRaises(ValueError):
            scan(y, y, v, np.array([[1., 0., 2.]]))
        total, stats = scan(y, y, v, [[0, 1, 2]])
        self.assertFalse(total.any() or stats.any())
        y[1] = .25
        a = trace(y, y*0., v)
        np.testing.assert_array_equal(a.weights, [0., 0., 1.])

    def test_histogram_variance_against_independent_quadrature(self):
        rng = np.random.default_rng(172)
        q = rng.uniform(-1., 8., size=(15, 6))
        q[:, 0] = q[:, 1]
        q[1] = 2.
        q[2] = [-2., 1., 1., 1., 5., 5.]
        q[3] = [4., 6., 9., 7., 6., 5.]
        p = rng.uniform(size=(len(q), 9))
        p[:, [1, 2, 6]] = 0.
        f = UniformBins(p, lower=-.25, width=.75)
        for t in (-10., 0., 1., 2., 2.19, 4., 7., 10.):
            expected = posterior(f, q, t)
            v = menu_variance(f, q, t, expected)
            for j, row in enumerate(q):
                menu = Menu(row, [t])
                edges = f.lower+f.width*np.arange(f.k+1)
                knots = np.unique(np.r_[edges, row, t].clip(edges[0], edges[-1]))
                # Two-point quadrature integrates the actual quadratic exactly.
                left, right = knots[:-1], knots[1:]
                mid, half = .5*(left+right), .5*(right-left)
                y = np.r_[mid-half/np.sqrt(3.), mid+half/np.sqrt(3.)]
                mass = half*f.p[j, np.searchsorted(edges, mid)-1]/f.width
                w = np.r_[mass, mass]
                law = np.einsum("i,ij->j", w, menu.encode(y))
                for l, (z, high, weights) in enumerate([
                        (menu.knots, menu.block == 1, law), (y, y >= t, w)]):
                    diff = np.abs(z[:, None]-row)
                    g = diff[:, [0]]-diff
                    for endpoint in [0, 1]:
                        gain = g*high[:, None] if endpoint else g
                        mean = np.einsum("i,ij->j", weights, gain)
                        np.testing.assert_allclose(mean, expected[j, endpoint], atol=1.e-12)
                        target = len(row)*np.sum(weights*np.var(gain-mean, axis=1))
                        self.assertAlmostEqual(v[j, endpoint, l], target, places=11)
