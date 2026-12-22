import unittest
from itertools import product

import numpy as np

from experiments.interval_tail import extreme, paired, solve


class IntervalTailTest(unittest.TestCase):
    def test_endpoints_miss_interior(self):
        a, b = np.array([1., -3., -3.]), np.array([1., 1., 2.])
        l, u = -2.*np.ones(3), 2.*np.ones(3)
        w = np.ones((1, 3))
        v = solve(a, b, l, u, w, .5, .5)
        end = max(paired(abs(a-y), abs(b-y), w, .5, .5).value
                  for y in map(np.array, product(*zip(l, u))))
        self.assertAlmostEqual(end, 4.)
        self.assertAlmostEqual(v.value, 14./3.)
        self.assertAlmostEqual(v.strike, 0.)

    def test_dominates_every_stop(self):
        rng = np.random.default_rng(256)
        a, b, y, l, u = rng.normal(size=(5, 105))
        l, u = np.minimum(l, u), np.maximum(l, u)
        for s in (0., .001, .5, 1., 3., 10.):
            z = extreme(a, b, l, u, s)
            for t in (0., .1, .5, 1., 3., 10.):
                def score(v):
                    return np.maximum(0., abs(a-v)-t)-np.maximum(0., abs(b-v)-s)
                for v in (l, u, np.clip(y, l, u), np.clip(b, l, u)):
                    self.assertTrue((score(z) >= score(v)-1.e-12).all())

    def test_exhaustive_integers(self):
        rng = np.random.default_rng(256)
        for _ in range(18):
            a, b, l = rng.integers(-3, 4, (3, 3))
            u = l+rng.integers(0, 4, 3)
            w = rng.integers(1, 6, (2, 3)).astype(float)
            value = solve(a, b, l, u, w, .2, .95)
            labels = product(*(range(i, j+1) for i, j in zip(l, u)))
            answer = max(paired(abs(a-y), abs(b-y), w, .2, .95).value
                         for y in map(np.array, labels))
            self.assertAlmostEqual(value.value, answer, places=10)
            self.assertAlmostEqual(value.peak.value, answer, places=10)

    def test_same_rows_overlapping_laws(self):
        a, b, y = np.array([1., 2., 4., 0.]), np.array([0., 2., 7., 1.]), np.full(4, .3)
        w = np.array([[0., .5, .5, 0.], [.2, .5, .1, .2], [.8, 0., .1, .1]])
        for l, u in ((.1, 1.), (.5, .5), (.9, .93)):
            expected = paired(abs(a-y), abs(b-y), w, l, u)
            v = solve(a, b, y, y, w, l, u)
            np.testing.assert_array_equal(v.labels, y)
            self.assertAlmostEqual(v.value, expected.value)
            self.assertAlmostEqual(solve(b, b, y-1., y+2., w, l, u).value, 0.)

    def test_single_interval_and_unequal_scales(self):
        for scale in (1.e-7, .5, 2.e6):
            self.assertAlmostEqual(solve([3*scale], [scale], [0], [scale], [3]).value/scale, 2.)
        self.assertEqual(solve([1], [1], [1], [1], [2]).value, 0.)

    def test_full_mean(self):
        rng = np.random.default_rng(265)
        a, b, l, u = rng.normal(size=(4, 47))
        l, u = np.minimum(l, u), np.maximum(l, u)
        d = np.maximum(abs(a-l)-abs(b-l), abs(a-u)-abs(b-u))
        weights = rng.random((3, len(a)))
        expected = max(np.average(d, weights=w) for w in weights)
        self.assertAlmostEqual(solve(a, b, l, u, weights, 1., 1.).value, expected)

    def test_two_ramps_and_ties(self):
        rng = np.random.default_rng(752)
        a, b, l, u = np.full(6, .5), np.zeros(6), np.full(6, -.2), np.full(6, 2.)
        for s, target in ((0., .5), (.1, .6), (.2, .7), (.8, .7), (1.6, 1.1), (3., 1.5)):
            np.testing.assert_allclose(abs(a-extreme(a, b, l, u, s)), target)
        for _ in range(36):
            rows = 101
            a, b, y = rng.integers(-2, 3, (3, rows))
            w = rng.integers(0, 5, (3, rows))
            v = solve(a, b, y-.5, y+.5, w, .01, .1)
            all_rows = solve(a, b, y-.5, y+.5, w, .01, .1, prune=False)
            self.assertAlmostEqual(v.value, all_rows.value, places=10)

    def test_pruning_keeps_full_mass(self):
        a, b = np.zeros(300), np.zeros(300)
        a[:11], b[:11] = 4., 3.
        w = np.array([np.ones(len(a)), np.arange(300., 0., -1)])
        small = solve(a, b, a*0.-.1, a*0.+.1, w, .01, .02)
        self.assertEqual(small.rows, 11)
        self.assertAlmostEqual(small.value, 1.)
        self.assertAlmostEqual(small.value, small.peak.value)

    def test_rejects_invalid_arguments(self):
        for args in (([], [], [], [], []), ([1], [1], [3], [2], [1]),
                     ([1], [1], [2], [3], [[0.], [1.]]), ([1], [1], [2], [3], [-1.]),
                     ([1], [1], [2], [np.inf], [1]), ([1], [1, 3], [2], [3], [1]),
                     ([1], [1], [2], [3], [1], .51, .5)):
            with self.assertRaises(ValueError):
                solve(*args)
