"""Checks for binary files subject to a minimum, including small margins."""
from fractions import Fraction
from math import comb
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from flagged import FlaggedFile
from quota import (_adjust, _settings, _weight, count_index, pooled_file,
                   pooled_vote, tail)


class Minimum(TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(127)
        self.m, self.t, self.r = 256, 16, 8

    def test_center_and_endpoints(self):
        for t in range(1, 60):
            for r in range(t+1):
                self.assertEqual(tail(t, r), sum(comb(t, j) for j in range(r, t+1)))
                if r:
                    target = (t*tail(t, r))**2
                    self.assertEqual(count_index(r, target), t)
                    self.assertEqual(count_index(r, target+Fraction(1, 5)), t+1)
        self.assertEqual(count_index(120, 0), 120)
        for r, ratio in [(0, 1), (True, 0), (1, -1), (3, 2.3)]:
            with self.assertRaises(ValueError):
                count_index(r, ratio)

    def test_numpy_fraction_avoids_fixed_width_products(self):
        for r, shift in [(2, 61), (8, 57), (16, 55)]:
            ratio = Fraction(np.int64(1), np.int64(2**shift+1))
            self.assertEqual(count_index(r, ratio), r)

    def test_one_missing_pair(self):
        # With 191 primaries the file must still reach 192 on branch zero.
        s = np.tile(np.arange(self.m), (self.t, 1))
        s[-1, 191:] = np.roll(s[-1, 191:], 1)
        with patch("quota._below", return_value=0):
            f = pooled_file(range(256), range(256), s, self.rng, d=64, r=8)
        self.assertEqual((f.count, int(f.secondary.sum())), (207, 16))
        self.assertEqual(_adjust(65, 1, 0, 16, 0), 16)
        self.assertEqual(_weight(256, 16, 8, 0, 148620), 0)

    def test_all_branches_and_types(self):
        m, t, r = self.m, self.t, self.r
        for partial in (True, False):
            s = np.tile(np.arange(m), (t, 1))
            for j in range(1, t):
                if partial:
                    s[j, 128+j:] = -1
                else:
                    s[j, 128+j:] = np.roll(s[j, 128+j:], 1)
            primary = set(np.flatnonzero((s == s[0]).all(axis=0)))
            for d in (0, 1, 64, 112):
                for branch in range(r+1):
                    ticket = (1 << branch)-1
                    with patch("quota._below", return_value=ticket):
                        f = pooled_file(range(m), range(m), s, self.rng, d=d, r=r)
                    n, flags = f.count, int(f.secondary.sum())
                    self.assertTrue(128+d <= n <= m)
                    self.assertTrue(flags == 0 or flags % t == branch)
                    self.assertEqual(set(f.left), set(range(m)))
                    self.assertEqual(set(f.right), set(range(m)))
                    unflagged = set(zip(f.left[:n][~f.secondary],
                                        f.right[:n][~f.secondary]))
                    self.assertEqual(unflagged, {(i, i) for i in primary})
                    values = FlaggedFile(n, np.ones(m), -np.ones(m), f.secondary)
                    self.assertEqual(pooled_vote(values, t, self.rng, d=d, r=r), -1)

    def test_no_room_and_no_unanimous_extras(self):
        for m in (256, 257):
            for a in (m, m-15, m-16, (m+1)//2):
                s = np.tile(np.arange(m), (16, 1))
                s[1:, a:] = -1
                s[0, a:] = -1
                with patch("quota._below", return_value=255):
                    f = pooled_file(range(m), range(m), s, self.rng, d=112, r=8)
                self.assertEqual(f.count-int(f.secondary.sum()), a)
                self.assertTrue((m+1)//2+112 <= f.count <= m)
                self.assertEqual(int(f.secondary.sum()) % 16, 0 if m-a < 16 else 8)

    def test_weight_and_tie(self):
        m, t, r = self.m, self.t, self.r
        wsum = _settings(m, t, 0, r)[2]
        h = 384*t*m**3
        expected = Fraction(8, wsum)
        for i in range(r, 0, -1):
            w = _weight(m, t, r, i, wsum)
            self.assertTrue(0 <= expected-w <= Fraction(2, h))
            expected = 64*t*expected**2
            y = np.ones(m)
            y[:64] = -1
            f = FlaggedFile(128+i, np.ones(m), y, np.arange(128+i) >= 128)
            threshold = w.denominator+i*w.numerator
            for ticket in (threshold-1, threshold):
                with patch("mismatch._below", return_value=ticket) as sample:
                    got = pooled_vote(f, t, self.rng, d=i, r=r)
                self.assertEqual(got, 1 if ticket < threshold else -1)
                sample.assert_called_once_with(self.rng, 2*w.denominator)

    def test_reject_inconsistent_calls(self):
        s = np.tile(np.arange(256), (16, 1))
        for d, r in [(113, 8), (0, 15), (0, 1), (0, True), (-1, 7)]:
            with self.assertRaises(ValueError):
                pooled_file(range(256), range(256), s, self.rng, d=d, r=r)
        s[1, :] = -1
        with self.assertRaises(ValueError):
            pooled_file(range(256), range(256), s, self.rng, d=0, r=8)
        for n, flags, d in [(128, 0, 1), (137, 9, 0), (135, 8, 1)]:
            f = FlaggedFile(n, np.ones(256), np.ones(256), np.arange(n) < flags)
            with self.assertRaises(ValueError):
                pooled_vote(f, 16, self.rng, d=d, r=8)
