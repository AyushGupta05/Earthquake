"""Deterministic checks for voting, arithmetic, the finite example and routing."""
from fractions import Fraction as Q
from itertools import product
from math import ceil, comb, sqrt
from unittest.mock import patch
import unittest

import numpy as np

import exact_learning as ex
import learning as learn


class Learning(unittest.TestCase):
    def test_integer_grid(self):
        for t in range(1, 81):
            for m in (1, 8, 10**8):
                h, a = learn.integer_weights(np.int16(t), m)
                self.assertEqual((a[0], a[t]), (0, h))
                for j in range(1, t):
                    self.assertLessEqual(t*a[j], h)
                    residual = Q((t-j)*a[j+1]**2, (j+1)*h)-a[j]
                    self.assertTrue(0 <= residual < 1)
            if t <= 10:
                self.assertTrue(all(Q(v, h) <= w for v, w in zip(a, ex.weights(t))))
        for method, w in ex.RULES.items():
            if method != "reference":
                h, a = learn.integer_weights(4, 8, method=method)
                self.assertEqual(tuple(Q(v, h) for v in a), w)

    def test_exact_quadratic_bound(self):
        for t, m in product((2, 3, 4, 5, 8), (2, 8, 2000)):
            h, a = learn.integer_weights(t, m)
            w = [Q(v, h) for v in a]
            cap = t*ex.weights(t)[1]**2+Q(1, h)
            for p in (Q(0), Q(1, 1000), Q(1, 4), Q(1, 2), Q(3, 4), Q(1)):
                lhs = sum(comb(t, j)*p**j*(1-p)**(t-j)*v*(v-2*p)
                          for j, v in enumerate(w))
                self.assertLessEqual(lhs, p*cap)

    def test_vote_jitter_and_orientation(self):
        rng = np.random.default_rng(4)
        draws = np.array([[0, 1, 2, -1]] + [[0, 1, -1, 2]]*3)
        x, y = [1, -1, 1, 1], [1, 1, 1, 1]
        h, _ = learn.integer_weights(4, 4)
        # True score equals 1/384 + 1/4.
        cut = h + h//384 + h//4
        for ticket, sign in ((cut-1, 1), (cut, -1)):
            with patch("learning._below", return_value=ticket):
                self.assertEqual(learn.vote(x, y, draws, rng), sign)
        self.assertEqual(learn.responses([0, 0, 5, 7], draws, rational=True),
                         (0, 0, Q(5, 384)+Q(7, 4), 0))
        np.testing.assert_allclose(learn.responses([0, 0, 5, 7], draws),
                                   [0, 0, 5/384+7/4, 0])
        with patch.object(learn, "_below", wraps=learn._below):
            self.assertEqual(learn.vote(x, x, [range(4)]*42, rng), 1)

    def test_threshold_distribution(self):
        for t in (16, 32, 63, 64, 128, 255, 256, 1024, 4095, 4096):
            last = (t.bit_length()-1)//2-2
            start = 0
            for j in range(last+1):
                size = 16**(last-j)
                for item in {start, start+size-1}:
                    with patch("learning._below", side_effect=[0]*(t+1)+[item]):
                        v = learn._threshold(t, None)
                    self.assertEqual(v, ceil(t/2+sqrt(t)/2**j))
                    self.assertTrue(t/2 < v <= t)
                start += size
            self.assertEqual(start, (16**(last+1)-1)//15)
            with patch("learning._below", side_effect=[0]*t+[1]):
                self.assertEqual(learn._threshold(t, None), t)

    def test_shuffled_file(self):
        x = list(range(4))
        draws = np.array([(1, 2, -1, 0), (1, 2, 3, 0)])
        for rule, n in (("fixed", 2), ("unanimous", 3), ("variable", 3)):
            file = learn.hard_file(x, x, draws, np.random.default_rng(1), rule=rule)
            self.assertEqual(file.count, n)
            self.assertEqual(set(vars(file)), {"count", "left", "right"})
            self.assertEqual(sorted(file.left), x)
            self.assertEqual(sorted(file.right), x)
            self.assertTrue(all(draws[0, i] == j
                                for i, j in zip(file.left[:n], file.right[:n])))

    def test_invalid_inputs(self):
        for a in ([[1, 0], [0, 1]], [[0, 0]], [[0., 1.]], [[-1, -1]], [[2, 1]]):
            with self.assertRaises(ValueError):
                learn.responses([1, 2], a)
        for args in ((1, False), (True, 2), (-1, 1), (0, 1), (1.1, 5)):
            with self.assertRaises(ValueError):
                learn.integer_weights(*args)
        with self.assertRaises(ValueError):
            learn.vote([1, 0], [1, -1], [[0, 1]], np.random.default_rng(9))
        with self.assertRaises(TypeError):
            learn.vote([1], [1], [[0]], None)
        with self.assertRaises(ValueError):
            learn.responses([float("nan")], [[0]])
        with self.assertRaises(ValueError):
            learn.responses([1, 2], np.array([[0, 1]], dtype="timedelta64[ms]"))

    def test_fixed_width_arguments(self):
        for fn in (ex.weights, ex.soft_upper, ex.hard_lower, ex.moment_audit,
                   lambda j: ex.exact(j, "nonlinear")):
            for kind in (np.int8, np.uint64, np.int64):
                self.assertEqual(fn(kind(4)), fn(4))
            for invalid in (True, np.bool_(True), 4., np.timedelta64(4, 'D')):
                with self.assertRaises(ValueError):
                    fn(invalid)
        z = Q(np.int64(2**62-1), 3)
        self.assertEqual(learn.responses([z, 0], [[0, 1]], rational=True),
                         ((2**62-1)//3, 0))

    def test_response_rounding(self):
        largest = float(np.finfo(float).max)
        tiny = float(np.finfo(float).smallest_subnormal)
        d = [[0, 1, 2, 3, 4, 5]] + [[0, 1, 2, 4, 5, 3]]*6 + [[0, 1, 2, 5, 3, 4]]*6
        for x in ([largest]*6, [tiny]*6, [tiny, 1, 0, largest, -largest, tiny],
                  [0, 0, 0, 0.5, -1.5, 0.1]):
            for method in ("raw", "nonlinear"):
                expected = learn.responses(x, d, method=method, rational=True)
                np.testing.assert_array_equal(learn.responses(x, d, method=method),
                                              list(map(float, expected)))
        d = [[0, 1, 2, 3], [0, 1, 3, 2]]
        np.testing.assert_array_equal(learn.responses([tiny]*4, d, method="raw"), [tiny]*4)

    def test_finite_signs(self):
        # Symmetry checks independent of the enumeration of shift histograms.
        def error(n):
            return sum(Q(comb(n, j)*5**j*3**(n-j), 8**n*(1+(2*j == n)))
                       for j in range(n//2+1))
        self.assertEqual(ex.exact(4, "reference")[0], error(4))
        for method in ("majority", "raw", "unanimous", "nonlinear"):
            self.assertEqual(ex.exact(1, method), (error(8), -Q(1, 2)))
        for j in range(1, 5):
            self.assertEqual(ex.exact(j, "raw")[1], Q(1, 8)-Q(5, 8*j))
            self.assertEqual(ex.exact(j, "unanimous")[1], Q(j-2, 2*j**4))
        self.assertEqual(ex.exact(4, "nonlinear")[0], Q(672454161, 2147483648))
        self.assertEqual(ex.hard_lower(4)/ex.soft_upper(4), Q(729, 4))

    def test_balanced_gains(self):
        for t in range(3, 8):
            ex.moment_audit(t)
        for t in range(4, 65):
            for j in range((t.bit_length()-1)//2-2):
                r = ceil(t/2+sqrt(t)/2**j)
                v = ceil(t/2+sqrt(t)/2**(j+1))
                for z in range(r, t+1):
                    self.assertLessEqual(comb(t, z), comb(t, z-r+v))


if __name__ == '__main__':
    unittest.main()
