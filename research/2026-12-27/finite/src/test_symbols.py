"""Round trips after a hidden common shuffle, including partial matches."""
from fractions import Fraction
from itertools import product
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from sharp import _direct_score, disputed_weight
from symbols import (_expand, _keep_rate, _limit, compressed_file, compressed_size,
                     compressed_vote, _decode, _encode, _unpack, complete_file, profile_file,
                     profile_size, restore, restore_profile, selected_file, selected_vote)


def _unshuffle(left, right, restored):
    # Tests pass unique integers as values. Actual signs need not be unique.
    out = np.full_like(restored, -1)
    out[:, left] = np.where(restored < 0, -1, right[restored])
    return out


class SymbolTest(TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(403)

    def test_partial_matchings(self):
        m = 3
        rows = np.arange(m)
        choices = [p for p in product(range(-1, m), repeat=m)
                   if len({j for j in p if j != -1}) == m-p.count(-1)]
        for pair in product(choices, repeat=2):
            draws = np.array(pair)
            f = complete_file(rows, rows, draws, self.rng)
            self.assertLess(max(f.marks), 8*m)
            original = _unshuffle(*restore(f, self.rng))
            self.assertTrue(np.array_equal(draws, original))
            # Include loops on filled positions, paths and cycles.
            for s in [0, 1, 3]:
                keep = self.rng.choice(m, s, replace=False)
                first, code = _encode(draws, keep)
                self.assertLess(max(code), 3+12*s)
                order = self.rng.permutation(m)
                got = _unshuffle(order, first[order], _decode(code[order], s))
                want = draws.copy()
                want[1, (draws[0] != draws[1]) & ~np.isin(rows, keep)] = -1
                self.assertTrue(np.array_equal(want, got))

    def test_complete_codes_with_missing_values(self):
        m = 63
        a = np.arange(m)
        for _ in range(50):
            draws = np.stack([self.rng.permutation(a) for _ in range(2)])
            draws[self.rng.random((2, m)) < .3] = -1
            f = complete_file(a, a, draws, self.rng)
            self.assertTrue(np.array_equal(_unshuffle(*restore(f, self.rng)), draws))

    def test_vote_in_displayed_coordinates(self):
        m = 40
        a = np.arange(m)
        draws = np.stack((a, np.r_[a[:20], np.roll(a[20:], 4)]))
        draws[0, -4:] = -1
        for s in (0, 3, 8, 40):
            x, y = self.rng.choice([-1, 1], (2, m))
            f = selected_file(x, y, draws, self.rng, s=s)
            z = _decode(f.marks, s)
            w = disputed_weight(m, 1)*m/(m+s)
            for center in [False, True]:
                score = _direct_score(f.left, f.right, z, center, w)
                n = score.denominator
                with patch("sharp._below", return_value=n-1) as ticket:
                    target = selected_vote(f, self.rng, s=s, center=center)
                    self.assertEqual(target, 1 if score >= 0 else -1)
                    ticket.assert_called_once_with(self.rng, 2*n)

    def test_malformed(self):
        for code, s in [([1, 1], None), ([0, 8], None), ([6, 0], 1),
                        ([3, 0], 1), ([7, 0], 1), ([-1, 0], 1),
                        ([3, 3], 0), ([8, 8], 2), ([0., 0.], 1)]:
            with self.assertRaises(ValueError):
                _decode(code, s)
        for s in [-1, 3, True, .1]:
            with self.assertRaises(ValueError):
                selected_file([0, 1], [1, 0], [[0, 1]]*2, self.rng, s=s)

    def _round_trip(self, draws):
        m = draws.shape[1]
        a = np.arange(m)
        f = profile_file(a, a, draws, self.rng)
        self.assertLess(max(f.marks), profile_size(m))
        self.assertTrue(np.array_equal(draws, _unshuffle(*restore_profile(f, self.rng))))

    def test_component_boundary_and_isolates(self):
        for m in (2, 3, 6, 7, 10, 31, 32, 1025):
            a = np.arange(m)
            self._round_trip(np.stack([a, a]))
            all_missing = np.tile(a, (2, 1))
            all_missing[:, :m//2] = -1
            self._round_trip(all_missing)
            b = a.copy()
            b[:m//2] = np.roll(b[:m//2], 1)
            self._round_trip(np.stack([a, b]))
            for _ in range(8):
                r = self.rng.permutation(m)[:m//2]
                x = self.rng.permutation(m)
                y = x.copy()
                y[r] = self.rng.permutation(x[r])
                for z in [x, y]:
                    z[self.rng.choice(r, size=m//7, replace=False)] = -1
                self._round_trip(np.stack([x, y]))

    def test_bad_profile(self):
        a = np.arange(8)
        with self.assertRaises(ValueError):
            profile_file(a, a, np.stack((a, np.roll(a, 1))), self.rng)
        for marks in [[1, 1, 2, 2], [0, 11, 2, 2], [0, 1, 3, 50]]:
            with self.assertRaises(ValueError):
                _unpack(marks)

    def test_compressed_partial_routes(self):
        for m in (2, 7, 25, 51, 99, 255, 1001, 2026):
            rows = np.arange(m)
            for _ in range(8):
                residual = self.rng.permutation(m)[:m//2]
                a = self.rng.permutation(m)
                b = a.copy()
                b[residual] = self.rng.permutation(a[residual])
                for side in [a, b]:
                    side[self.rng.choice(residual, size=m//6, replace=False)] = -1
                draws = np.stack((a, b))
                f = compressed_file(rows, rows, draws, self.rng)
                self.assertTrue(0 <= min(f.marks) <= max(f.marks) < compressed_size(m))
                z, rate = _expand(f.marks)
                got = _unshuffle(f.left, f.right, z)
                shared = (a >= 0) & (a == b)
                count = m-int(shared.sum())
                self.assertEqual(rate, _keep_rate(m, count))
                want = draws.copy()
                if count > _limit(m):
                    ranked = f.marks < _limit(m)
                    active = np.isin(rows, f.left[ranked]) & np.isin(b, f.right[ranked])
                    want[1, ~shared & ~active] = -1
                    self.assertLessEqual(int(ranked.sum()), _limit(m))
                self.assertTrue(np.array_equal(got, want))

    def test_compressed_weight_and_limit(self):
        self.assertLess(compressed_size(1000000), 499999)
        m = 101
        a = np.arange(m)
        b = a.copy()
        b[:m//2] = np.roll(b[:m//2], 1)
        for second in (a, b):
            x, y = self.rng.choice([-1, 1], (2, m))
            f = compressed_file(x, y, [a, second], self.rng)
            z, rate = _expand(f.marks)
            weight = disputed_weight(m, 2)/(1+rate)
            if rate < 1:
                weight *= Fraction(9981, 10000)
            for center in (True, False):
                score = _direct_score(f.left, f.right, z, center, weight)
                n = score.denominator
                with patch("sharp._below", return_value=n-1) as ticket:
                    got = compressed_vote(f, self.rng, center=center)
                    self.assertEqual(got, 1 if score >= 0 else -1)
                    ticket.assert_called_once_with(self.rng, 2*n)
        with self.assertRaises(ValueError):
            compressed_file(a, a, [a, np.roll(a, 1)], self.rng)
