import unittest

import numpy as np

from experiments.robust_checks import boxes, random_match, triples
from experiments.robust_pairs import (defect, distances, extend, floor_and_edges, match,
                                       optimize, witness)


class PairTests(unittest.TestCase):
    def test_intervals(self):
        for length in (1, 2, 3, 4, 5):
            x = (10*np.repeat(np.arange(length), 3)+np.tile([0, 2, 4], length))[:, None]
            y = 6*np.repeat(np.arange(length), 3)+np.tile([0, 2, 4], length)
            d = distances(x-1., x+1., 1.)
            self.assertEqual(defect(d)[0], 2.)
            c = np.ones(len(y), dtype=int)
            edge = floor_and_edges(d, y)[1]
            self.assertEqual(match(edge, c), (3*length, 2*length))
            q = optimize(d, y, c[None, :], [0.])
            self.assertAlmostEqual(q.value, 3*length)
            self.assertAlmostEqual(q.lower, q.value)
            np.testing.assert_allclose(q.errors, 1.)

    def test_group_price(self):
        lo = np.array([[1.], [1.]])
        d = distances(lo, lo, 7.)
        a = np.array([[1., 0.], [0., 1.]])
        fit = optimize(d, [1., 3.], a, [.25, .75])
        np.testing.assert_allclose(fit.prices, .5)
        np.testing.assert_allclose(fit.errors, [.75, 1.25])
        self.assertAlmostEqual(fit.value, .5)
        np.testing.assert_allclose(extend(lo, lo, 7., [1., 3.], fit.errors, lo), 1.75)
        with self.assertRaises(ValueError):
            extend(lo, lo, 7., [1., 3.], [.5, .75], lo)

    def test_bands(self):
        d = np.array([[0., 0.], [3., 0.]])
        a = np.array([[.5, .5]])
        q = optimize(d, [0., 6.], a, [3.], bands=([1., 3.], [1., 4.]))
        self.assertAlmostEqual(q.value, -1.5)
        with self.assertRaises(ValueError):
            optimize(d, [0., 6.], a, [3.], ([2., 1.], [4., 1.]))
        with self.assertRaises(ValueError):
            optimize(d, [0., 6.], a, [3.], ([1., 5.], [1., 7.]))
        with self.assertRaises(ValueError):
            witness(d)

    def test_unpriced_rows(self):
        d = np.zeros((3, 3))
        q = optimize(d, [3., 4., 12.], [[1., 0., 0.]], [3.])
        self.assertAlmostEqual(q.value, -3.)
        self.assertAlmostEqual(q.errors[0], 0.)
        self.assertGreaterEqual(q.errors[2], 9.)
        z = optimize([[0.]], [3.], [[1.]], [1.])
        self.assertAlmostEqual(z.value, -1.)
        self.assertEqual(len(z.edges), 0)

    def test_checks(self):
        for i in range(12):
            boxes(i)
            random_match(i)
        self.assertEqual(sum(x["labels"] for x in triples()), 3**6*81)

    def test_inputs(self):
        with self.assertRaises(ValueError):
            distances([[2.]], [[1.]], 1.)
        with self.assertRaises(ValueError):
            distances([[2.]], [[2.]], -1.)
        with self.assertRaises(ValueError):
            optimize([[0.]], [1.], [[-1.]], [0.])
        with self.assertRaises(ValueError):
            match(np.zeros((2, 2)), [1., .5])
