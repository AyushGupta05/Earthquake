"""Finite checks of the row construction in Appendix E. No training data."""

import itertools as it
from fractions import Fraction as Q
import math
import unittest

import numpy as np

from select_blocks import row_diagnostic, select_rows


class TestRows(unittest.TestCase):
    def test_kept_order_and_empty_blocks(self):
        left = np.arange(24).reshape(2, 4, 3)
        s = np.array([[3, 0, 1, 2], [2, 0, 3, 1]])
        t = np.array([[2, 0, 1, 3], [0, 3, 1, 2]])
        right = np.take_along_axis(10*left, s.argsort(axis=1)[:, :, None], axis=1)
        a, b = select_rows(left, right, [s, t])
        self.assertEqual((a.index, b.index), (0, 1))
        np.testing.assert_array_equal(a.left, left[0, 1:3])
        np.testing.assert_array_equal(a.right, 10*a.left)
        self.assertEqual(b.left.shape, (0, 3))
        self.assertEqual(b.right.shape, (0, 3))
        self.assertEqual(select_rows([[1]], [[2]], [[[0]], [[0]]])[0].right[0], 2)
        for bad in ([s], [s, s[:, ::2]], [s, s*0], [s, s+1], [s, s*1.0]):
            with self.assertRaises(ValueError):
                select_rows(left, right, bad)
        with self.assertRaises(ValueError):
            select_rows(left, right[:, :3], [s, t])

    def test_draw_diagnostic(self):
        # Two blocks share the same shift index with a nonuniform joint law.
        draws = np.array([[[0, 1, 2], [1, 2, 0]],
                          [[0, 2, 1], [2, 0, 1]],
                          [[1, 2, 0], [0, 1, 2]]])
        weights = np.array([.55, .35, .10])
        p = sum(w * np.eye(3)[s] for w, s in zip(weights, draws))
        c = (p*p).sum(axis=2)
        actual = np.zeros(2)
        for ids in it.product(range(3), repeat=4):
            ix = list(ids)
            actual += np.prod(weights[ix]) * row_diagnostic(draws[ix])
        np.testing.assert_allclose(actual, (c*(1-c)).mean(axis=1))
        self.assertLess(actual[0], c[0].mean()*(1-c[0].mean()))

    def test_subset_bound(self):
        # Enumerate the actual and reconstructed list densities for all
        # subsets J, without conditioning the truth on matching guesses.
        for m in range(1, 5):
            perms = np.array(list(it.permutations(range(m))))
            weights = np.arange(1., len(perms)+1)
            weights /= weights.sum()
            p = sum(w*np.eye(m)[s] for w, s in zip(weights, perms))
            c = np.sum(p*p, axis=1)
            vals = np.array(list(it.product([-1., 1.], repeat=2*m)))
            x, y = vals[:, :m], vals[:, m:]
            for L in (.02, .8):
                densities = 1 + np.sqrt(L/m) * x[:, None, :] * y[:, perms]
                actual = np.sum(np.prod(densities, axis=2) * weights, axis=1)
                for mask in it.product([False, True], repeat=m):
                    keep = np.array(mask)
                    recon = np.sum(np.prod(densities[:, :, keep], axis=2) * weights, axis=1)
                    err = np.mean((actual-recon)**2)
                    bound = math.exp(L)*(1+L)*L/m*c[~keep].sum()
                    self.assertLessEqual(err, bound + 1e-13)

    def test_tent_contrast(self):
        # Every possible ideal transcript up to five rows, including
        # zero-likelihood transcripts at the noiseless endpoint.
        for lam in (Q(1, 8), Q(2, 3), Q(1)):
            for n in range(6):
                for obs in it.product([-1, 0, 1], repeat=n):
                    a = math.prod(1+lam*x for x in obs)
                    b = math.prod(1-lam*x for x in obs)
                    if a+b:
                        u = abs(Q(a-b, a+b))
                        self.assertEqual(min(u, max(0, lam-u)), 0)

        # Normalize by lambda on the single-flag event. Enumerate all
        # ternary lists and all four-entry weights with denominator 6.
        ys = list(it.product([-1, 0, 1], repeat=4))
        masses = [Q(4**y.count(0), 6**4) for y in ys]
        for v in it.product(range(7), repeat=4):
            if sum(v) != 6:
                continue
            c = Q(sum(w*w for w in v), 36)
            us = [abs(Q(sum(w*a for w, a in zip(v, y)), 6)) for y in ys]
            self.assertEqual(sum(w*u**2 for w, u in zip(masses, us)), c/3)
            self.assertEqual(sum(w*u**4 for w, u in zip(masses, us)), c*c/3)
            tent = sum(w*min(u, 1-u) for w, u in zip(masses, us))
            self.assertGreaterEqual((3*tent+c)**2, c)


if __name__ == "__main__":
    unittest.main()
