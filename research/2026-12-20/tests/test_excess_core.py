from unittest import TestCase

import numpy as np

from experiments.projection import UniformBins
from experiments.excess_core import panels, strata


def gain(q, y, threshold):
    loss = np.abs(q-y)
    vector = loss[0]-loss
    return np.array([vector, vector*(y >= threshold)])


def reference(law, q, w, threshold):
    """Integrate the piecewise quadratics with two-point Gaussian quadrature."""
    mu = np.zeros((2, q.shape[1]))
    variance = np.zeros(2)
    for i, masses in enumerate(law.p):
        pieces = []
        for j, p in enumerate(masses):
            lo = law.lower+j*law.width
            hi = law.lower+(j+1)*law.width
            mid = [x for x in list(q[i])+[threshold] if lo < x < hi]
            edges = [lo]+sorted(set(mid))+[hi]
            for a, b in zip(edges[:-1], edges[1:]):
                for x in (-1./np.sqrt(3.), 1./np.sqrt(3.)):
                    y = (a+b)/2.+x*(b-a)/2.
                    pieces.append(((b-a)/law.width*.5*p, gain(q[i], y, threshold)))
        mean = sum(p*z for p, z in pieces)
        mu += w[i]*mean/len(w)
        for p, z in pieces:
            variance += (w[i]/len(w))**2*p*(z-mean).var(axis=1)*q.shape[1]
    return mu, variance


class ExactVarianceTest(TestCase):
    def test_piecewise_quadratic_and_quantiles(self):
        rng = np.random.default_rng(164)
        for n, m, k in ((1, 2, 1), (7, 11, 5), (8, 3, 13)):
            p = rng.uniform(.1, .6, size=(n, k))
            p[:, 1::2] = 0.
            f = UniformBins(p, -1.25, .4)
            w = rng.uniform(.01, 3., size=n)
            w /= w.mean()
            x = rng.uniform(-3., 4., size=(n, m))
            x[:, 1] = -.45
            y = np.arange(n, dtype=float)-1.25
            u = rng.random((11, n))
            for t in (-4., -1.25, -.45, .1, 100.):
                out = panels(f, y, w, x, t, u)
                mu, v = reference(f, x, w, t)
                np.testing.assert_allclose(out.mean, mu, atol=3.e-13)
                np.testing.assert_allclose(out.variance, v, atol=2.e-13)
                for j, z in enumerate([y]+[f.quantile(a) for a in u]):
                    scores = np.array([gain(q, a, t) for q, a in zip(x, z)])
                    expected = np.average(scores, axis=0, weights=w)
                    squares = np.sum(scores.var(axis=2)*m*w[:, None]**2, axis=0)
                    np.testing.assert_allclose(out.gains[j], expected, atol=1.e-13)
                    np.testing.assert_allclose(out.squares[j], squares, atol=2.e-12)
                self.assertEqual(out.n, n)

    def test_zeros_and_atoms_at_boundaries(self):
        law = UniformBins([[0., .5, 0., .5, 0.]], 0., 1.)
        q = np.array([[1., 2., 4., 5.]])
        data = panels(law, [2.], [1.], q, 2., [[0.], [.5]])
        np.testing.assert_array_equal(data.gains[0], gain(q[0], 2., 2.))
        np.testing.assert_array_equal(data.gains[1], gain(q[0], 1., 2.))
        np.testing.assert_array_equal(data.gains[2], gain(q[0], 3., 2.))
        same = panels(law, [2.], [1.], np.full_like(q, .3), 2., np.empty((0, 1)))
        np.testing.assert_array_equal(same.variance, 0.)
        self.assertEqual(same.envelope, 0.)

    def test_stratified_jitters(self):
        law = UniformBins([[.3, .7], [1., 0.], [0., 1.], [.5, .5]], 0., 1.)
        y = np.array([0., 3., -1., 1.5])
        for length in (1, 2, 7, 65):
            u = strata(law, y, length, 167)
            self.assertEqual(u.shape, (length-1, len(y)))
            np.testing.assert_array_equal(u, strata(law, y, length, 167))
            idx = np.floor(np.vstack([law.prob(y), u])*length).astype(int).clip(0, length-1)
            np.testing.assert_array_equal(np.sort(idx, axis=0),
                                          np.tile(np.arange(length)[:, None], (1, len(y))))

    def test_guard_inputs(self):
        law = UniformBins([[.5, .5]], 0., 1.)
        for w, u in (([0.], [[0.]]), ([1.], [[1.]]), ([1.], [[np.nan]]),
                     ([1.], [[-.1]]), ([1.], [[.1, .2]])):
            with self.assertRaises(ValueError):
                panels(law, [1.], w, np.array([[0., 1.]]), .5, u)
