"""Dense and sparse implementations of the balanced accuracy comparison."""
from fractions import Fraction as Q
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from balanced import (_cells, _centered, _vote, balanced_direct_choice,
                      balanced_file_choice, balanced_marked_choice)
from sharp import disputed_weight, two_file
from symbols import compressed_file, selected_file


class Balanced(TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1189)

    def test_centered_score(self):
        for m in (2, 5, 14, 17, 39):
            for _ in range(8):
                a = self.rng.permutation(m)
                b = a.copy()
                nonfixed = self.rng.permutation(m)[:m//2]
                b[nonfixed] = self.rng.permutation(a[nonfixed])
                for side in (a, b):
                    side[self.rng.choice(nonfixed, size=m//6, replace=False)] = -1
                W = np.full((m, m), Q(0))
                w = disputed_weight(m, 2)/2
                for draw in (a, b):
                    for i, j in enumerate(draw):
                        if j >= 0:
                            W[i, j] = Q(1) if a[i] == b[i] else w
                x, y = self.rng.choice([-1, 1], size=(2, m))
                C = W-np.outer(W.sum(axis=1), W.sum(axis=0))/W.sum()
                self.assertTrue((C.sum(axis=0) == 0).all() and (C.sum(axis=1) == 0).all())
                expected = x.astype(object) @ C @ y.astype(object)
                self.assertEqual(expected, _centered(x, y, _cells([a, b]), w))
                self.assertEqual(-expected, _centered(x, -y, _cells([a, b]), w))
                self.assertEqual(0, _centered(np.ones(m), y, _cells([a, b]), w))

    def test_jitter_width_two(self):
        for score in (Q(0), Q(5, 4), Q(-3, 7)):
            h = 2*score.denominator
            for ticket in [h+score.numerator-1, h+score.numerator]:
                with patch("balanced._below", return_value=ticket) as coin:
                    got = _vote(score, self.rng)
                    self.assertEqual(got, 1 if ticket < h+score.numerator else -1)
                    coin.assert_called_once_with(self.rng, 2*h)

    def test_released_values(self):
        # Known synthetic routing, including missing partners.
        m = 400
        rows = np.arange(m)
        a = rows.copy()
        b = rows.copy()
        b[:m//2] = np.roll(a[:m//2], 1)
        b[0] = a[4] = -1
        draws = np.array([a, b])
        x = np.where(rows%4 == 0, -1, 1)
        for sign in (-1, 1):
            labels = x*sign
            self.assertEqual(sign, balanced_direct_choice(x, -x, labels, draws, self.rng))
            for binary in [False, True]:
                f = two_file(rows, labels, draws, self.rng, binary=binary)
                v = x[f.left]
                self.assertEqual(sign, balanced_file_choice(f, v, -v, self.rng))
            for s in [None, 5]:
                f = (compressed_file(rows, labels, draws, self.rng) if s is None else
                     selected_file(rows, labels, draws, self.rng, s=s))
                v = x[f.left]
                self.assertEqual(sign, balanced_marked_choice(f, v, -v, self.rng, s=s))

    def test_reject_inconsistent(self):
        x = np.ones(6)
        a = np.arange(6)
        for draws in [[a], [a, np.roll(a, 1)], [a, a, a]]:
            with self.assertRaises(ValueError):
                balanced_direct_choice(x, -x, x, draws, self.rng)
        f = two_file(a, x, [a, a], self.rng, binary=True)
        with self.assertRaises(ValueError):
            balanced_file_choice(f, x[:3], x[:3], self.rng)
