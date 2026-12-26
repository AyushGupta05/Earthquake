import itertools
import math
import unittest

import numpy as np
from scipy.special import logsumexp

from experiments import resolvent as r
from experiments import resolvent_checks as checks


def reference(matrix):
    """Explicit enumeration of all subsets. Independent of the quadrature."""
    n, dim = matrix.shape
    logs = np.log(matrix, out=np.full_like(matrix, -np.inf), where=matrix > 0.)
    result = []
    for i in range(n):
        terms = []
        for s in range(n):
            for subset in itertools.combinations([x for x in range(n) if x != i], s):
                value = logs[list(subset)].sum(0) if s else np.zeros(dim)
                terms.append(value - math.log(n*math.comb(n-1, s)))
        result.append(logsumexp(np.asarray(terms), axis=0))
    return np.array(result)


class Resolvent(unittest.TestCase):
    def test_optimizers_and_gauss(self):
        rows = list(checks.optimizers())
        self.assertEqual(len(rows), 45)
        for k in (1, 2, 5, 31, 127, 2000, 5000):
            for budget in (1., .9999999999, .25, .01, 1.e-120):
                t = r.level(k, budget)
                self.assertAlmostEqual(r.log_price(t, k), math.log(budget), delta=1.e-11)
            m = r.grid(k)
            self.assertLessEqual(m.count, k//2+1)
            self.assertLessEqual(m.error*(1.+math.sqrt(k+1)), 1.e-12)
            u, left, a = r.gauss(m.count)
            for power in {0, 1, 2*m.count-1, k}:
                self.assertAlmostEqual((power+1)*np.dot(a, u**power), 1., delta=1.e-11)
            self.assertTrue(np.array_equal(left, u[::-1]))
        self.assertAlmostEqual(math.exp(r.level(31)), 10.1467510719, places=9)
        self.assertEqual(r.node_count(128, 0.), 65)
        self.assertLess(r.grid(5000).count, 350)

    def test_full_dynamic_range_and_mixtures(self):
        rng = np.random.default_rng(1860)
        for n in (1, 2, 5, 9):
            x = 10.**rng.uniform(-280, 280, (n, 37))
            x[:, 0] = 0.
            x[:, 1] = 1.
            x[0, 2:] = 0.
            e = reference(x)
            z = r.log_integrals(x)
            np.testing.assert_allclose(z, e, atol=5.e-12, rtol=1.e-14)
            np.testing.assert_allclose(r.log_integrals(x, ceiling=2.),
                                       np.minimum(e, 2.), atol=1.e-12)
            p = rng.random(x.shape[1])
            p /= p.sum()
            w = r.weights(x, prior=p)
            expected = np.exp(np.minimum(0., math.log(.25)+logsumexp(e+np.log(p), axis=1)))
            np.testing.assert_allclose(w, expected, atol=1.e-12, rtol=0.)
        y, h = rng.normal(size=(2, n, 3))
        est, weights = r.estimate(y, h, x, prior=p)
        np.testing.assert_allclose(est, np.mean(h+weights[:, None]*(y-h), axis=0))

    def test_exclusion_and_clipping(self):
        rng = np.random.default_rng(1861)
        for n in (2, 63, 65, 135, 4097):
            a = rng.normal(size=(4, n))
            y = r._exclusive(a)
            for j in (0, n//2, n-1):
                b = a.copy()
                b[:, j] = 1.e99
                np.testing.assert_array_equal(y[:, j], r._exclusive(b)[:, j])
                np.testing.assert_allclose(y[:, j], np.delete(a, j, axis=1).sum(1), atol=1.e-11)
        x = rng.uniform(.4, 1.6, size=(213, 13))
        x[:, 0] = 20.
        z = r.log_integrals(x)
        for i in (4, 209):
            other = x.copy()
            other[i] = 0.
            np.testing.assert_array_equal(z[i], r.log_integrals(other)[i])
        np.testing.assert_allclose(np.minimum(5., z), r.log_integrals(x, ceiling=5.))
        np.testing.assert_allclose(r.weights(x), 1.)
        x = x[:, 1:]
        np.testing.assert_allclose(r.log_integrals(x), r.log_integrals(x, exact=True), atol=1.e-11)

    def test_parity_with_one_shared_bank(self):
        bits = np.array(list(itertools.product((0, 1), repeat=6)))
        words = bits[bits.sum(1) % 4 == 0]
        expected = checks.parity_values(5, True)
        for row in bits:
            x = 2.*(row[:, None] == words.T)
            np.testing.assert_allclose(r.weights(x), .25*expected[row.sum()-row], atol=1.e-13)

    def test_input_validation(self):
        for x in ([[np.inf]], [2., 1.], [[np.nan]], [[]], [[-1.]]):
            with self.assertRaises(ValueError):
                r.weights(x)
        for p in ([0., 1.], [.4, .2], [-1., 2.]):
            with self.assertRaises(ValueError):
                r.weights([[1., 2.]], prior=p)
        with self.assertRaises(ValueError):
            r.estimate([[1.]], [[1.]], [[1.], [1.]])
        with self.assertRaises(ValueError):
            r.grid(-1)
        with self.assertRaises(ValueError):
            r.log_price(-1., 3)
