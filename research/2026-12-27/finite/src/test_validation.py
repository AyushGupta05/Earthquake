"""The count comparison, its released file and its limits."""
from unittest import TestCase

import numpy as np

from sharp import two_file
from validation import compare, corrected, regret_bound, winning_scales


class Counts(TestCase):
    def test_release(self):
        g = np.random.default_rng(2013)
        for m in (2, 5, 11, 50):
            for _ in range(10):
                y = g.integers(2, size=m)
                pred = g.integers(2, size=(9, m))
                a, b = g.permutation(m), g.permutation(m)
                f = two_file(np.arange(m), y, [a, b], g, binary=True)
                got = compare(pred[:, f.left], f.right, (~f.secondary).sum())
                raw = (pred == y[a]).mean(axis=1)
                cross = (pred[:, :, None] == y[None, None, :]).mean(axis=(1, 2))
                rate = ((a == b).sum()-1)/(m-1)
                self.assertEqual(got.scale, rate)
                np.testing.assert_allclose(got.apparent, raw)
                np.testing.assert_allclose(got.independent, cross)
                want = raw-(1-rate)*cross if rate > 0 else cross
                np.testing.assert_allclose(got.score, want, atol=1e-14)
                np.testing.assert_array_equal(got.best(), np.flatnonzero(want >= want.max()-1e-10))

    def test_clip_is_not_used_for_ranking(self):
        pred = [[1, 1, 0, 0, 1, 0], [1, 1, 0, 1, 1, 0]]
        got = compare(pred, pred[0], 2)
        np.testing.assert_array_equal(got.estimated, [1, 1])
        np.testing.assert_array_equal(got.best(), [0])
        for h in (0, 1):
            v = compare(pred, pred[0], h)
            np.testing.assert_array_equal(v.score, v.independent)
            np.testing.assert_array_equal(v.estimated, v.independent)
        np.testing.assert_array_equal(compare(pred, pred[0], 6).best(), [0])

    def test_same_ranking_across_objective_scale(self):
        x = np.array([[.42, .52, .9], [.61, .82, .73]])
        r = np.array([[.4], [.6]])
        y = np.array([.43, .41, .58])
        rank, est = corrected(x, y, r)
        np.testing.assert_allclose(est, np.clip(rank/r, 0, 1))

    def test_reject_nonfiles(self):
        for a, y, h in [([[2, 1]], [1, 0], 0), ([[0, 1]], [1, np.nan], 2),
                        ([[0, 0]], [0], 0), ([0, 1], [0, 1], 0), ([], [], 0)]:
            with self.assertRaises(ValueError):
                compare(a, y, h)
        for h in (-1, False, 0.0, 2, 4):
            with self.assertRaises(ValueError):
                compare([[0, 1, 1]], [0, 0, 1], h)

    def test_stability_matches_exact_scores(self):
        from fractions import Fraction as F
        from itertools import product
        # Use the complete binary pool to build triples for all margins,
        # and the exact positive endpoints between every pair of scores.
        for m in range(2, 9):
            a = np.array(list(product(range(2), repeat=m)))
            for p in range(m+1):
                y = np.arange(m) < p
                # Two competitors with crossing, identical and parallel lines.
                for i in range(min(15, len(a))):
                    pool = a[[i, (3*i+2) % len(a), (7*i+3) % len(a)]]
                    A = [F(int((f == y).sum()), m) for f in pool]
                    M = [F(int((f[:, None] == y).sum()), m*m) for f in pool]
                    pts = {F(0), F(1)}
                    for j, k in product(range(3), repeat=2):
                        if M[j] != M[k]:
                            u = 1-(A[j]-A[k])/(M[j]-M[k])
                            if 0 < u < 1:
                                pts.add(u)
                    pts = sorted(pts)
                    for j in range(3):
                        band = winning_scales(pool, y, j)
                        for u in pts[1:]+[(l+h)/2 for l, h in zip(pts, pts[1:])]:
                            values = [v-(1-u)*z for v, z in zip(A, M)]
                            present = band is not None and band[0] <= u <= band[1]
                            self.assertEqual(present, values[j] == max(values))

    def test_ranking_example_and_bound(self):
        from fractions import Fraction as F
        t = np.arange(128)
        a = np.tile([t < 32, t < 0], (1, 64))
        y = np.tile((t < 11) | ((32 <= t) & (t < 53)), 64)
        observed = compare(a, y, 1024)
        np.testing.assert_array_equal(observed.apparent, [.671875, .75])
        np.testing.assert_array_equal(observed.best(), [0])
        self.assertEqual(winning_scales(a, y, 0), (F(0), F(3, 8)))
        self.assertEqual(winning_scales(a, y, 1), (F(3, 8), F(1)))
        for j, want in enumerate([0., .46428429553262845]):
            self.assertAlmostEqual(regret_bound(a, y, 1024, j, variance=1024, scale=1), want)
            self.assertEqual(regret_bound(a, y, 1, j, variance=1024, scale=1), 1)
        self.assertEqual(regret_bound(a[:1], y, 0, 0, variance=1024, scale=1), 0)

    def test_bound_at_fixed_placement(self):
        # Constant prediction contrasts have no placement error.
        y = np.array([1, 0, 0, 0])
        a = np.array([[1]*4, [0]*4])
        for h in (2, 4):
            for j, expected in enumerate([.5, 0.]):
                self.assertAlmostEqual(regret_bound(a, y, h, j, variance=4, scale=1), expected)
        for j in [-1, 2, 1., True]:
            with self.assertRaises(ValueError):
                winning_scales(a, y, j)
        for v, b, d in [(4, -1, .05), (None, 1, .1), (4, 1, 0),
                        (4, 1, 1), (np.nan, 2, .01), (-1, 2, .02)]:
            with self.assertRaises(ValueError):
                regret_bound(a, y, 4, 0, variance=v, scale=b, delta=d)
