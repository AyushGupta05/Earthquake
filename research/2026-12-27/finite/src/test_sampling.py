"""Finite checks for the posterior-only extractor and known-law baseline."""
from itertools import combinations, product
from math import sqrt
import unittest

import numpy as np

from directional import best
from oracle import approximate, summary, marks, _cost, _cut, oracle_file
from sampling import posterior_files, _greedy, _route, _pilot


class Extraction(unittest.TestCase):
    def test_no_match_agreements(self):
        x = np.arange(4)
        samples = [[[-1, 2, 0, -1]], [[-1, 2, 1, -1]]]
        f, = posterior_files([x], [10*x], samples, np.random.default_rng(8))
        self.assertEqual((f.count, f.left[0], f.right[0]), (1, 1, 20))
        self.assertEqual(set(vars(f)), {"count", "left", "right"})

    def test_joint_inputs_and_hidden_routes(self):
        m = 10
        a = np.arange(m)
        x = np.stack([a, 2*a], axis=1)
        for full in (True, False):
            s = np.array([[a, a[::-1]], [a[::-1], a], [a, a[::-1]]])
            if not full:
                s[0, 1, -3:] = -1
            for t, k in product(range(1, 4), [None, 0, 1, 8, 9, 10]):
                f = posterior_files([x, x], [x, x], s[:t], np.random.default_rng(7),
                                    full=full, counts=None if k is None else [k, k])
                if k is None:
                    expected = [m, m if full else m-3] if t == 1 else [0, 0]
                else:
                    expected = [k, k]
                self.assertEqual([z.count for z in f], expected)
                for block in f:
                    for out in (block.left, block.right):
                        np.testing.assert_array_equal(out[out[:, 0].argsort()], x)
                        self.assertFalse(np.shares_memory(out, x))

    def test_degenerate_laws(self):
        for m in (1, 3, 9, 19):
            v = np.arange(m)
            for n in range(m+1):
                s = np.where(v < n, v[::-1], -1)
                draws = np.broadcast_to(s, (5, 1, m))
                f, = posterior_files([v], [v], draws, np.random.default_rng(7))
                self.assertEqual(f.count, n)
                np.testing.assert_array_equal(s[f.left[:n]], f.right[:n])
                self.assertEqual(summary(np.eye(m)[v[::-1]]*(v < n)[:, None])[1], 0.)

    def test_empirical_ties(self):
        s = np.array([[0, 1, 2], [-1, 1, 0]])
        a, b, _ = _pilot(s, 1, False)
        self.assertEqual((a, b), ([1], [1]))
        v = np.arange(5)
        f, = posterior_files([v], [v], [[v]], np.random.default_rng(2), counts=[4])
        self.assertTrue(np.array_equal(f.left[:4], f.right[:4]))
        g, = posterior_files([v], [v], [[v]], np.random.default_rng(2),
                             counts=[4], full=True)
        self.assertEqual(sum(g.left[:4] != g.right[:4]), 1)

    def test_streamed_cover(self):
        batches = np.array([[0, 1, 2, 3, 4, -1, -1], [0, 1, 2, 3, 5, 4, 6]])
        add = _greedy(range(4), range(4), batches)
        self.assertEqual(add, [(4, 4), (6, 6)])
        x, y = _route(range(4), range(4), add, [0, 1, 2, 3])
        self.assertEqual((x, y), ([4, 6, 2, 3], [0, 1, 4, 6]))

    def test_invalid(self):
        v = np.arange(3)
        rng = np.random.default_rng(0)
        for bad in [[[0, 0, 1]], [[0, -2, 1]], [[-1, 1, 3]], [[0., 1., 2.]]]:
            with self.assertRaises(ValueError):
                posterior_files([v], [v], [bad], rng)
        with self.assertRaises(ValueError):
            posterior_files([v], [v], [[[-1, 1, 2]]], rng, full=True)
        with self.assertRaises(ValueError):
            posterior_files([v], [v], [[v]], rng, counts=[4])

class KnownPosterior(unittest.TestCase):
    def test_biclique_encoding(self):
        for entries in product([0, 1], repeat=4):
            a = np.reshape(entries, (2, 2))
            p = np.full((4, 4), .25)
            p[:2, :2] -= .25*a
            for h in (1, 2):
                k = 4-h
                threshold = sqrt(k)*.75
                exact = best(p, k)[0]
                clique = any(a[np.ix_(r, c)].all() for r in combinations(range(2), h)
                             for c in combinations(range(2), h))
                self.assertEqual(abs(exact-threshold) < 1e-14, clique)

    def test_cut(self):
        for entries in product([0., .25, .5], repeat=4):
            p = np.reshape(entries, (2, 2))
            for price in (.25, .625, 1.):
                a, b = _cut(p, range(2), range(2), price)

                def value(x, y):
                    return price*(len(x)+len(y)) + sum(p[i, j] for i in range(2)
                                                       for j in range(2)
                                                       if i not in x and j not in y)
                sets = [(), (0,), (1,), (0, 1)]
                self.assertEqual(value(a, b), min(value(x, y) for x, y in product(sets, repeat=2)))

    def test_large_near_full(self):
        m = 105
        k = m-3
        p = np.eye(m)
        p[k:, k:] = np.array([[.31, .31, .31], [.31, 0, 0], [.31, 0, 0]])
        value, x, y = approximate(p, k)
        self.assertAlmostEqual(value, _cost(p, x, y))
        self.assertLess(value, .25)
        self.assertAlmostEqual(summary(p)[3], 2/sqrt(k))
        f = oracle_file(np.arange(m), np.arange(m), p, k, np.random.default_rng(40))
        self.assertAlmostEqual(_cost(p, f.left[:k], f.right[:k]), value)

    def test_same_probabilities_different_geometry(self):
        for m in (3, 7, 19, 101):
            k, eps = m-1, 1/m
            a = np.eye(m)
            a[-1, -1], a[-2, -2] = eps, 1-eps
            b = a.copy()
            b[-1, -1], b[-2, -1] = 0, eps
            np.testing.assert_array_equal(sorted(a.flat), sorted(b.flat))
            np.testing.assert_allclose(summary(a)[:3], summary(b)[:3])
            self.assertEqual(summary(a)[3], eps)
            self.assertEqual(summary(b)[3], 0.)
            self.assertAlmostEqual(approximate(a, k)[0], eps+eps/sqrt(k))
            self.assertAlmostEqual(approximate(b, k)[0], eps/sqrt(k))

    def test_extreme_small(self):
        self.assertEqual(summary([[0.]]), (0., 0., 0, 0.))
        self.assertEqual(summary([[1e-200]]), (1e-200, 1e-200, 0, 1e-200))
        np.testing.assert_array_equal(marks([[0.]]), [[False]])
        with self.assertRaises(ValueError):
            approximate([[.5, .6], [0., 0.]], 1)

