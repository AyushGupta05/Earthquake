"""Check sample release, count transport and edge-wise uncertainty."""

import itertools as it
import math
import unittest

import numpy as np

from shuffled import File, capped_value, count_costs, diagnostic, recount, shuffled_rows, training_files


class TestRelease(unittest.TestCase):
    def test_pairing_orientation(self):
        rng = np.random.default_rng(41)
        left = np.arange(24).reshape(2, 6, 2)
        s = np.array([[5, 0, 2, 4, 3, 1], [0, 2, 5, 4, 1, 3]])
        t = np.array([[0, 2, 5, 4, 3, 1], [2, 5, 4, 1, 3, 0]])
        right = np.take_along_axis(7*left, s.argsort(axis=1)[:, :, None], axis=1)
        x, y = shuffled_rows(left, right, [s, t], rng)
        np.testing.assert_array_equal(x.right, 7*x.left)
        np.testing.assert_array_equal(np.sort(x.left, axis=0), left[0, 3:])
        self.assertEqual(y.left.shape, (0, 2))
        self.assertEqual(y.right.shape, (0, 2))
        files = training_files(left, right, [s, t], rng)
        self.assertEqual([f.count for f in files], [3, 0])
        np.testing.assert_array_equal(files[0].right[:3], 7*files[0].left[:3])
        for i, f in enumerate(files):
            np.testing.assert_array_equal(np.sort(f.left, axis=0), left[i])
            np.testing.assert_array_equal(np.sort(f.right, axis=0), 7*left[i])
        with self.assertRaises(ValueError):
            training_files(left, right, [s, t*0], rng)
        with self.assertRaises(TypeError):
            training_files(left, right, [s, t], None)

    def test_few_unknowns(self):
        for m in (1, 4, 5, 11, 100):
            x = np.arange(m)[None, :]
            s, t = x.copy(), x.copy()
            t[0, -2:] = t[0, -2:][::-1]
            a, = training_files(x, x, [s, t], np.random.default_rng(m))
            n = m if m == 1 else m-2
            self.assertEqual(a.count, n)
            np.testing.assert_array_equal(np.sort(a.right), x[0])
            np.testing.assert_array_equal(np.sort(a.left), x[0])
            # Exactly two swaps across the boundary in the nontrivial cases.
            self.assertEqual(int(np.sum(a.left != a.right)), 2*(m-n))
        z = File(1, np.zeros(1), np.zeros(2))
        with self.assertRaises(ValueError):
            recount(z, 1, np.random.default_rng(10))

    def test_conservation(self):
        rng = np.random.default_rng(12)
        vals = np.arange(9)
        for i, j in it.product(range(10), repeat=2):
            file = File(i, vals, 11*vals)
            out = recount(file, j, rng)
            self.assertEqual(out.count, j)
            np.testing.assert_array_equal(np.sort(out.left), vals)
            np.testing.assert_array_equal(np.sort(out.right), 11*vals)
            np.testing.assert_array_equal(file.left, vals)
            np.testing.assert_array_equal(file.right, 11*vals)
            if 0 < i-j <= j:
                self.assertEqual(int(np.sum(out.right != 11*out.left)), 2*(i-j))
            else:
                np.testing.assert_array_equal(out.right, 11*out.left)

    def test_cap_against_independent_dual(self):
        rng = np.random.default_rng(29)
        for n in (1, 2, 5, 10):
            residual = rng.random(n)**4
            for s in (.5, 1., 1.5, math.sqrt(n), 2*math.sqrt(n)):
                val = capped_value(residual, s)
                # Bound by a feasible point and the dual of the norm constraint.
                # A general SLSQP solve stopped early on small coefficients.
                lo, hi = 0., math.sqrt(n)
                for _ in range(80):
                    mid = (lo+hi)/2
                    w = np.minimum(1/s, residual/(2*mid))
                    if np.sum(w*w) > 1:
                        lo = mid
                    else:
                        hi = mid
                w = np.minimum(1/s, residual/(2*hi))
                lower = np.sum(w*residual)
                upper = lower + hi*(1-np.sum(w*w))
                self.assertLessEqual(lower, val+1e-12)
                self.assertLessEqual(val, upper+1e-12)
                self.assertLess(upper-lower, 1e-12)
        self.assertEqual(capped_value(np.zeros(4), 2), 0)
        with self.assertRaises(ValueError):
            diagnostic(np.array([[.7, .3], [.2, .8]]))

    def test_q_formula(self):
        for m in range(1, 36):
            for q in range(1, m+1):
                p = np.eye(m)
                p[-q:, -q:] = 1/q
                s, d = diagnostic(p)
                self.assertAlmostEqual(s, math.sqrt(m-q+1))
                self.assertAlmostEqual(d, (q-1)/max(q, s))

    def test_equal_marginal_counts_do_not_suffice(self):
        # Perfect correlation versus anticorrelation. Marginals match.
        for m in (1, 4, 25):
            a = [[0, 0], [m, m]]
            b = [[0, m], [m, 0]]
            p = [.5, .5]
            f, r, w = count_costs(a, p, b, p)
            self.assertAlmostEqual(w, math.sqrt(m))
            self.assertAlmostEqual(f, w/2)
            self.assertAlmostEqual(r, w/2)

    def test_directed_coupling_by_enumeration(self):
        rng = np.random.default_rng(320)
        for n in range(2, 7):
            x = rng.integers(0, 18, size=(n, 3))
            y = rng.integers(0, 18, size=(n, 3))
            p = np.ones(n)/n
            f, r, w = count_costs(x, p, y, p)
            costs = [np.sqrt(y[list(a)]) - np.sqrt(x) for a in it.permutations(range(n))]
            self.assertAlmostEqual(f, min(np.maximum(c, 0).sum()/n for c in costs))
            self.assertAlmostEqual(r, min(np.maximum(-c, 0).sum()/n for c in costs))
            self.assertAlmostEqual(w, min(np.abs(c).sum()/n for c in costs))

    def test_disagreement_and_marking_bounds(self):
        rng = np.random.default_rng(247)
        for m in range(2, 9):
            perms = np.array([rng.permutation(m) for _ in range(7)])
            for alpha in (.05, .8, 12.):
                mass = rng.dirichlet(np.full(len(perms), alpha))
                p = sum(w*np.eye(m)[s] for w, s in zip(mass, perms))
                p = np.clip(p, 0., 1.)
                s, d = diagnostic(p)
                v, eps = s*s, 2e-12
                high = np.max(p, axis=1) > .5
                self.assertLessEqual(min(1, (m-v)/math.sqrt(m)), 8*d+eps)
                low = np.where(high[:, None], 0., p)
                mark = np.broadcast_to(high[:, None], p.shape).copy()
                order = np.argsort(-low.ravel())
                mark.flat[order[:math.ceil(v)]] = True
                other = p[~mark]
                self.assertLessEqual(np.sqrt(np.sum(other**2)), 2*d+eps)
                self.assertLessEqual(math.sqrt(other.sum()/m), 6*d+eps)
                mark_cost = 0.
                release_cost = 0.
                disagree = 0.
                for i, a in enumerate(perms):
                    k = mark[range(m), a].sum()
                    mark_cost += mass[i]*abs(math.sqrt(k)-s)
                    for j, b in enumerate(perms):
                        same = a == b
                        n = same.sum()
                        w = np.sum(1-p[range(m), a][same])
                        pair = mass[i]*mass[j]
                        disagree += pair * abs(math.sqrt(n)-s)
                        release_cost += pair*w/math.sqrt(max(n, 1))
                self.assertLessEqual(mark_cost, 13*d+eps)
                self.assertLessEqual(disagree, 4*d+eps)
                self.assertLessEqual(release_cost, 5*d+eps)


if __name__ == "__main__":
    unittest.main()
