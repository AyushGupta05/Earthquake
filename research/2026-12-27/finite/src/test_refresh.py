"""Check the repeat-bound rule with synthetic permutations and partial matches."""
from fractions import Fraction as Q
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from refresh import bracket, direct_choice, file_choice, limiting_error, weight
from sharp import disputed_weight, two_file


class Repeated(TestCase):
    def test_clean_and_knots(self):
        m = 10**7
        for j in (1, 2):
            self.assertLessEqual(abs(j*weight(m, j, 0)-disputed_weight(m, j)), Q(1, m*m))
        for j, rate, n in [(0, ".05", 5), (0, ".2", 8), (1, ".05", 7),
                           (1, ".1", 8), (2, ".08", 10), (2, ".15", 12)]:
            l, h = bracket(m, j, Q(rate))
            self.assertLessEqual(l, Q(1, n))
            self.assertLessEqual(Q(1, n), h)
            self.assertLessEqual(h-l, Q(1, m*m))
            # At x=1/n we have nu=x*x.
            want = Q(n+1, n*n+1) if j else Q(0)
            self.assertLessEqual(abs(weight(m, j, Q(rate))-want), Q(1, m*m))

    def test_phase_with_different_gaps(self):
        for c2 in (Q(1), Q(9, 25), Q(1, 10**10)):
            # Floating point here only chooses rates well on either side.
            t = 1/(1+np.sqrt(2)*np.exp(float(c2)/8))
            lo, hi = Q(float(t)-1e-12), Q(float(t)+1e-12)
            for j in (0, 1, 2):
                self.assertGreater(bracket(10**10, j, lo, c2=c2)[0], 0)
                self.assertEqual(bracket(10**10, j, hi, c2=c2), (0, 0))
                self.assertEqual(weight(100, j, 1, c2=c2), 0)
            self.assertEqual(len({limiting_error(j, hi, c2=c2) for j in range(3)}), 1)
        self.assertEqual(weight(500, 2, Q(".39")), 0)
        self.assertGreater(weight(500, 2, Q(".39"), c2=Q(9, 25)), 0)

    def test_original_and_released_positions(self):
        rng = np.random.default_rng(139)
        for m in (2, 7, 14, 31):
            for rho in (0, Q(".2"), 1):
                for copy in (False, True):
                    a = rng.permutation(m)
                    b = a.copy()
                    if not copy:
                        idx = rng.permutation(m)[:m//2]
                        b[idx] = rng.permutation(a[idx])
                        a[idx[0]] = b[idx[-1]] = -1
                    x, y = rng.choice([-1, 1], (2, m))
                    for j in (0, 1, 2):
                        args = dict(rho=rho, c2=Q(9, 16))
                        w = weight(m, j, **args)
                        # Dense score in the original positions. Compare to the
                        # sparse score after a file shuffle without exposing its key.
                        mat = np.full((m, m), Q(0))
                        for i in range(m):
                            if a[i] == b[i] and a[i] >= 0:
                                mat[i, a[i]] = Q(1)
                            elif j:
                                for dest in (a[i], b[i])[:j]:
                                    if dest >= 0:
                                        mat[i, dest] = w
                        mat -= np.outer(mat.sum(axis=1), mat.sum(axis=0))/mat.sum()
                        score = x.astype(object) @ mat @ y.astype(object)
                        with patch("refresh._vote", side_effect=lambda s, _: s):
                            if j == 2:
                                got = direct_choice(x, -x, y, [a, b], rng, **args)
                            else:
                                f = two_file(x, y, [a, b], rng, binary=bool(j))
                                got = file_choice(f, f.left, -f.left, rng, **args)
                        self.assertEqual(got, score)

    def test_invalid_inputs(self):
        for vals in [(2, True, 0), (1, 2, 0), (2, 3, 0), (8, 0, -1), (3, 0, Q(4, 3))]:
            with self.assertRaises(ValueError):
                bracket(*vals)
        for val in (0.2, True, np.bool_(False), "0.2"):
            with self.assertRaises(TypeError):
                bracket(4, 1, val)
        with self.assertRaises(ValueError):
            weight(10, 1, 0, c2=0)
        self.assertEqual(bracket(np.uint64(90), np.uint8(2), np.int64(0)), bracket(90, 2, 0))
        rng = np.random.default_rng(906)
        x = np.ones(5, dtype=int)
        with self.assertRaises(ValueError):
            direct_choice(x, -x, x, [np.arange(5)], rng, rho=0)
        with self.assertRaises(ValueError):
            direct_choice(x, -x, x, [np.arange(5), np.roll(np.arange(5), 1)], rng, rho=1)
