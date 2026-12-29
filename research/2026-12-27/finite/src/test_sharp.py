"""Two-draw votes, with independent dense checks of the centered score."""
from fractions import Fraction as Q
from itertools import product
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from few import agreement_file
from flagged import FlaggedFile
from sharp import (_padding, _bracket, _curve, _direct_score, binary_choice, binary_vote,
                   direct_choice, direct_vote, disputed_weight, two_file, two_vote)


class TwoDraws(TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(907)

    def test_enclosures(self):
        for j in (1, 2):
            for m in (2, 3, 18, 10000, 10**8, 10**20):
                lo, hi = _bracket(j, m*m)
                self.assertLessEqual(_curve(j, lo)[1], 0)
                self.assertGreaterEqual(_curve(j, hi)[1], 0)
                w = disputed_weight(m, j)
                self.assertEqual(_curve(j, lo)[2], w)
                self.assertLessEqual(_curve(j, hi)[2]-w, Q(1, m*m))

    def test_all_partial_residual_pairs(self):
        # Four rows. Two certain links; seven choices on the last two.
        m = 4
        w = disputed_weight(m, 2)/2
        choices = [(1, 0, a, b) for a, b in product((-1, 2, 3), repeat=2)
                   if a < 0 or a != b]
        for left, right in product(choices, repeat=2):
            s = np.array([left, right])
            matrix = np.full((m, m), Q(0))
            for row in s:
                for i, j in enumerate(row):
                    if j >= 0:
                        matrix[i, j] = 1 if left[i] == right[i] else w
            centered = matrix  # no block on four rows
            for _ in range(4):
                x, y = self.rng.choice([-1, 1], size=(2, m)).tolist()
                for center, a in [(True, centered), (False, matrix)]:
                    score = sum(x[i]*y[j]*a[i, j] for i, j in product(range(m), repeat=2))
                    self.assertEqual(score, _direct_score(x, y, s, center))

    def test_only_the_ordered_unanimous_block_is_centered(self):
        for m in (13, 14, 27, 28, 39, 55, 56):
            order = self.rng.permutation(m)
            a = self.rng.permutation(m)
            b = a.copy()
            variable = order[:m//2]
            b[variable] = np.roll(b[variable], 1)
            a[variable[0]] = b[variable[1]] = -1
            draws = np.stack([a, b])
            block = np.flatnonzero((a >= 0) & (a == b))[:m//14]
            for w in (disputed_weight(m, 2)/2, Q(3, 20)):
                matrix = np.full((m, m), Q(0))
                for row in (a, b):
                    for i, j in enumerate(row):
                        if j >= 0:
                            matrix[i, j] = 1 if a[i] == b[i] else w
                for i, l in product(block, repeat=2):
                    matrix[i, a[l]] -= Q(1, len(block))
                for _ in range(5):
                    x, y = self.rng.choice([-1, 1], size=(2, m)).tolist()
                    dense = np.array(x, dtype=object) @ matrix @ y
                    self.assertEqual(dense, _direct_score(x, y, draws, True, w))

    def test_literal_agreement_vote(self):
        # Two disputed products and a primary tie.
        f = FlaggedFile(6, np.ones(6), np.array([1, 1, -1, -1, 1, 1]),
                        np.arange(6) >= 4)
        b = disputed_weight(6, 1)
        edge = b.denominator+2*b.numerator
        for ticket in (edge-1, edge):
            with patch("mismatch._below", return_value=ticket) as coin:
                got = binary_vote(f, self.rng)
            self.assertEqual(got, 1 if ticket < edge else -1)
            coin.assert_called_once_with(self.rng, 2*b.denominator)

    def test_original_and_shuffled_orders(self):
        m = 10000
        s = np.tile(np.arange(m), (2, 1))
        s[1, m//2:] = np.roll(s[1, m//2:], 1)
        x = np.array([-1, 1]*(m//2))
        for sign in [-1, 1]:
            y = sign*x
            f = agreement_file(x, y, s, self.rng)
            self.assertEqual(direct_choice(x, -x, y, s, self.rng), sign)
            self.assertEqual(direct_vote(x, y, s, self.rng, center=False), sign)
            self.assertEqual(binary_choice(f, f.left, -f.left, self.rng), sign)
            self.assertEqual(binary_vote(f, self.rng), sign)

    def test_reject_inconsistent_calls(self):
        for m, j in [(1, 1), (4, 3), (2, True)]:
            with self.assertRaises(ValueError):
                disputed_weight(m, j)
        for s in [[[0, 1]], [[0, 1], [-1, -1]], [[0, 0], [1, 0]]]:
            with self.assertRaises(ValueError):
                direct_vote([1, 1], [1, 1], s, self.rng)
        f = FlaggedFile(1, np.ones(4), np.ones(4), np.array([False]))
        with self.assertRaises(ValueError):
            binary_vote(f, self.rng)

    def test_few_or_no_agreements(self):
        m = 32
        x = np.ones(m)
        for common in (0, 1, 5, 7, 8, 9, 16, 32):
            partial = np.where(np.arange(m) < common, np.arange(m), -1)
            for first in [np.arange(m), partial]:
                draws = np.stack((first, partial))
                more = int(sum(first >= 0))-common
                expected = common-int(common >= 8)*(m//14)+more*disputed_weight(m, 2)/2
                self.assertEqual(_direct_score(x, x, draws, True, allow_misses=True), expected)
                for binary in (True, False):
                    f = two_file(x, x, draws, self.rng, binary=binary)
                    self.assertEqual(f.count, int(sum(first >= 0)) if binary else common)
                    if common >= 8:
                        self.assertEqual(two_vote(f, self.rng), 1)
                        self.assertEqual(direct_vote(x, x, draws, self.rng, allow_misses=True), 1)
        self.assertEqual({_padding(m, 7, self.rng) for _ in range(200)}, {-3, -1, 1, 3})
        self.assertEqual(_padding(m, 8, self.rng), 0)

    def test_noise_changes_all_four_votes(self):
        from symbols import selected_file, selected_vote
        x = np.ones(32)
        empty = np.full((2, 32), -1)
        for val in (-3, 3):
            with patch('sharp._padding', return_value=val) as noise:
                want = val//3
                for binary in (True, False):
                    f = two_file(x, x, empty, self.rng, binary=binary)
                    self.assertEqual(two_vote(f, self.rng), want)
                self.assertEqual(direct_vote(x, x, empty, self.rng, allow_misses=True), want)
                f = selected_file(x, x, empty, self.rng, s=1)
                self.assertEqual(selected_vote(f, self.rng, s=1, allow_misses=True), want)
                self.assertEqual(noise.call_count, 4)
                noise.assert_called_with(32, 0, self.rng)
