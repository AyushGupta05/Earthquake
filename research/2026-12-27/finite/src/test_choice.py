"""Deterministic checks for selection from the released lists."""
from fractions import Fraction as Q
from itertools import product
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from choice import (_score, choose, choose_agreement, choose_nested,
                    choose_unanimous, disagreement, unanimous_draws)
from few import agreement_file
from directional import File
from learning import hard_file


class ModelChoice(TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(322)

    def test_predictions_follow_shuffled_features(self):
        # Agreement never changes a disagreement value. There is one fresh bit
        # per tied row. The original predictions and file must not change.
        for m in [8, 9, 31, 256]:
            x = np.arange(m)
            k = (m+1)//2
            f = hard_file(x, np.where(x % 2, -1, 1), [x, np.where(x < k, x, -1)],
                          self.rng, rule="unanimous")
            plus = np.where(f.left % 2, -1, 1)
            orig = plus.copy()
            self.assertEqual(f.count, k)
            self.assertEqual(choose(f, plus, -plus, self.rng), 1)
            self.assertEqual(choose(f, -plus, plus, self.rng), -1)
            np.testing.assert_array_equal(orig, plus)
        a, b = np.random.default_rng(931), np.random.default_rng(931)
        plus, minus = [1, 1, -1, -1, 1], [1, -1, 1, -1, 1]
        u = 2*b.integers(0, 2, size=3, dtype=np.int8)-1
        np.testing.assert_array_equal(disagreement(plus, minus, a),
                                      [u[0], 1, -1, u[1], u[2]])

    def test_signed_vote_and_jitter_law(self):
        m = 8
        x = [1, 1, -1, 1, -1, 1, -1, 1]
        y = [1, -1, 1, 1, 1, -1, -1, -1]
        for n, flip in product(range(4, 9), range(2)):
            f = File(n, np.arange(m), np.array(y))
            a, b = (y, x) if flip else (x, y)
            s, d = _score(a, b, n)
            want = sum(a[i]*b[i] for i in range(n))
            if n <= 6:
                want -= Q(b[0]*(a[1]-a[n]), 4)
            self.assertEqual(Q(s, d), want)
            votes = []
            for ticket in range(2*d):
                with patch("choice._below", side_effect=[flip, ticket]):
                    votes.append(choose(f, x, -np.array(x), self.rng))
            self.assertEqual(Q(votes.count(1), 2*d),
                             min(1, max(0, (1+Q(want))/2)))

    def test_all_eight_row_signs(self):
        signs = list(product((-1, 1), repeat=8))
        for x, y in product(signs, repeat=2):
            s, d = _score(x, y, 4)
            raw = sum(a*b for a, b in zip(x[:4], y[:4]))
            self.assertEqual(s, 4*raw-y[0]*(x[1]-x[4]))
            self.assertEqual(d, 4)

    def test_rejects_missing_or_invalid_slots(self):
        x = np.ones(8)
        for n in [True, 3, 9, 4.0]:
            with self.assertRaises(ValueError):
                choose(File(n, x, x), x, -x, self.rng)
        for arg in [(x, x, 0*x), (x, x, x[1:]), (x, x[:4], x),
                    (np.full(8, np.nan), x, x), (x, x, x.astype(bool))]:
            y, plus, minus = arg
            with self.assertRaises(ValueError):
                choose(File(4, x, y), plus, minus, self.rng)
        with self.assertRaises(TypeError):
            choose(File(4, x, x), x, x, None)
        with self.assertRaises(ValueError):
            choose(File(4, x[:7], x[:7]), x[:7], x[:7], self.rng)

    def test_two_draw_agreement_decoder(self):
        # The disputed 4 vote against the only noncancelling unanimous vote.
        x = np.arange(9)
        y = np.array([1, -1, 1, -1, 1, -1, -1, -1, -1])
        f = agreement_file(x, y, [x, [0, 1, 2, 3, 4, 6, 7, 8, 5]], self.rng)
        a = np.ones(9, dtype=int)
        self.assertEqual(int(f.secondary.sum()), 4)
        np.testing.assert_array_equal(f.secondary, f.left >= 5)
        # After weighting, the score is +1/5. Exact jitter chooses + with 6/10.
        for sign in [-1, 1]:
            with patch("mismatch._below", side_effect=range(10)):
                decisions = [choose_agreement(f, sign*a, -sign*a, 2, self.rng)
                             for _ in range(10)]
            self.assertEqual(decisions.count(1), 5+sign)
        with self.assertRaises(ValueError):
            choose(f, a, -a, self.rng)
        with self.assertRaises(ValueError):
            choose_agreement(File(9, x, y), a, -a, 2, self.rng)
        with self.assertRaises(ValueError):
            choose_agreement(f, a[:-1], -a[:-1], 2, self.rng)

    def test_nested_and_random_ties(self):
        p = [1, 1, -1, 1, -1, 1]
        q = [-1, 1, -1, -1, -1, -1]
        y = np.array([1, -1, -1, 1, -1, 1])
        f = File(5, np.arange(6), y)
        self.assertEqual(choose_nested(f, p, q, self.rng), 1)
        self.assertEqual(choose_nested(File(5, f.left, -y), p, q, self.rng), -1)
        with self.assertRaises(ValueError):
            choose_nested(f, q, p, self.rng)
        for ticket in range(2):
            with patch("choice._below", return_value=ticket):
                self.assertEqual(choose_nested(File(4, f.left, [1]*6), p, q, self.rng),
                                 2*ticket-1)

    def test_finite_draw_budget(self):
        for bound, draws in [(0, 3), (Q(1, 100), 55), (Q(1, 10), 505), (1, 1258)]:
            self.assertEqual(unanimous_draws(1_000_000, bound), draws)
        self.assertEqual(unanimous_draws(1_000_000), 1258)
        self.assertEqual(unanimous_draws(1_000_000, Q(1, 1000)), 10)
        self.assertEqual(unanimous_draws(1_000_000, Q(12, 10**6)), 3)
        self.assertEqual(unanimous_draws(1_000_000, Q(13, 10**6)), 6)
        for m in [10_000, 10_001, 12_345, 100_000, 10**25+7]:
            for b in [Q(1, 500), Q(1, 10), Q(1, 4), Q(4, 5), Q(1)]:
                k = unanimous_draws(m, b)

                def feasible(t):
                    return ((t >= 5 and (t-5)**2 >= 25*m*b*b)
                            or (4*t >= 30 and (4*t-30)**2*m >= 25*(m+1)**2))
                self.assertTrue(feasible(k))
                self.assertFalse(feasible(k-1))
        for m, b in [(9999, 0), (1e4, 0), (10000, True), (10000, np.nan),
                     (10000, -Q(1, 10)), (10000, 2)]:
            with self.assertRaises(ValueError):
                unanimous_draws(m, b)

    def test_unanimous_decoder(self):
        a = np.ones(8)
        for pos in (1, 2, 3):
            y = np.where(np.arange(8) < pos, 1, -1)
            f = File(4, np.arange(8), y)
            for coin in range(2):
                with patch("choice._below", return_value=coin):
                    out = choose_unanimous(f, a, -a, self.rng)
                self.assertEqual(out, 2*coin-1 if pos == 2 else pos-2)
        f = agreement_file(a, a, [np.arange(8)], self.rng)
        with self.assertRaises(ValueError):
            choose_unanimous(f, a, -a, self.rng)
