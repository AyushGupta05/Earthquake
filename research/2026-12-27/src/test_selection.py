"""Check the learner and audit the symmetrization proof on all small cases."""

import itertools as it
import math
import unittest

import numpy as np

from select_blocks import diagnostic_interval, overlap_diagnostic, select


class TestSelection(unittest.TestCase):
    def test_observed_index_direction_and_ties(self):
        x = np.stack([np.arange(4), np.arange(4) + 5])
        draws = np.array([[[1, 2, 0, 3], [0, 1, 2, 3]],
                          [[1, 2, 3, 0], [1, 2, 3, 0]]])
        y = np.take_along_axis(10*x, np.argsort(draws[0], axis=1), axis=1)
        rows = select(x, y, draws, np.random.default_rng(11))
        self.assertEqual([u.index for u in rows], [0])
        np.testing.assert_array_equal(rows[0].right, 10*rows[0].left)
        np.testing.assert_array_equal(np.sort(rows[0].left), np.arange(4))
        self.assertFalse(np.array_equal(rows[0].left, np.arange(4)))
        bad = draws.copy()
        bad[0, 1, 1] = 0
        with self.assertRaises(ValueError):
            select(x, y, bad, np.random.default_rng(11))
        with self.assertRaises(ValueError):
            overlap_diagnostic(draws)

    def test_diagnostic(self):
        perms = np.array([[0, 1, 2], [1, 0, 2], [2, 0, 1]])
        weights = np.array([.65, .2, .15])
        estimate, keep, cost = 0.0, 0.0, 0.0
        for a, b, c, d in it.product(range(3), repeat=4):
            ix = [a, b, c, d]
            mass = np.prod(weights[ix])
            estimate += mass * overlap_diagnostic(perms[ix, None])[0]
            agree = np.mean(perms[a] == perms[b])
            keep += mass * (agree >= .5)
            cost += mass * (1 - agree)
        P = sum(w * np.eye(3)[row] for w, row in zip(weights, perms))
        C = np.sum(P**2) / 3
        self.assertAlmostEqual(estimate, C * (1 - C))
        self.assertAlmostEqual(cost, 1 - C)
        self.assertLessEqual(abs(keep - (C >= .5)), 2 * min(C, 1-C))
        lo, hi = diagnostic_interval(np.full((1000, 2), estimate))
        self.assertTrue(lo <= math.sqrt(C) - C <= hi)

    def test_all_small_permutations(self):
        # Exact sum over the full discrete reference space and all conjugates.
        for m in range(1, 6):
            perms = np.array(list(it.permutations(range(m))))
            pairs = np.array(list(it.product([-1, 1], repeat=2*m)))
            x, y = pairs[:, :m], pairs[:, m:]
            L = .25
            r = L / m
            density = np.prod(1 + np.sqrt(r) * x[:, None, :] * y[:, perms], axis=2)
            np.testing.assert_allclose(density.mean(axis=0), 1.0, atol=1e-12)
            d0 = density[:, 0]
            index = {tuple(row): j for j, row in enumerate(perms)}
            inverse = np.argsort(perms, axis=1)
            for j, perm in enumerate(perms):
                k = int(np.sum(perm != perms[0]))
                cross = np.mean(d0 * density[:, j])
                fixed = (1 + r)**(m - k)
                self.assertLessEqual(fixed - 1e-12, cross)
                self.assertLessEqual(cross, fixed * np.exp(k*r*r/2) + 1e-12)
                conjugates = np.take_along_axis(inverse, perm[perms], axis=1)
                ix = [index[tuple(s)] for s in conjugates]
                loss = np.mean((d0 - density[:, ix].mean(axis=1))**2)
                self.assertLessEqual(loss, math.exp(L) * (2*L**2 + 2*L) * (k/m)**2 + 1e-12)

    def test_correlated_block_bound(self):
        # Kept and omitted blocks share the latent index.
        m = 3
        perms = np.array(list(it.permutations(range(m))))
        p = np.array([.42, .2, .15, .1, .08, .05])
        signs = np.array(list(it.product([-1, 1], repeat=m)))
        x = np.repeat(signs, len(signs), axis=0)
        y = np.tile(signs, (len(signs), 1))
        r = .12
        omission = np.prod(1 + np.sqrt(r) * x[:, None, :] * y[:, perms], axis=2)
        retain = omission[:, [0, 0, 0, 0, 1, 2]]
        coupled = np.einsum("ij,kj,j->ik", retain, omission - 1, p)
        second = lambda mat: np.einsum("ij,ik->jk", mat, mat)/len(mat)
        exact = np.sum(p[:, None]*p[None, :]*second(retain)*(second(omission)-1))
        self.assertAlmostEqual(np.mean(coupled**2), exact)
        C = np.sum(sum(w*np.eye(m)[s] for w, s in zip(p, perms))**2)/m
        L = r*m
        self.assertLessEqual(exact, math.exp(2*L)*(L + L**2/2)*C)


if __name__ == "__main__":
    unittest.main()
