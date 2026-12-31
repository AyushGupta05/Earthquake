"""Deterministic checks for selection from the released lists."""
from fractions import Fraction as Q
from itertools import product
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from choice import (_level_weights, _score, _switch, _weighted_score, choose,
                    choose_agreement, choose_calibrated, choose_nested,
                    choose_unanimous, disagreement, predict_complements,
                    predict_flagged_complements, unanimous_draws)
from few import agreement_file
from flagged import FlaggedFile, flagged_file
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

    def test_constant_switch_uses_all_labels(self):
        m = 10_000
        x = np.arange(m)
        p = np.ones(m, dtype=int)
        # Equality at five root m keeps the candidate. Changing one unused
        # label triggers a constant with the opposite sign to the prefix.
        for sign, extra in product((-1, 1), (0, 1)):
            y = -sign*p
            y[4000:9250+extra] = sign
            self.assertEqual(y.sum(), sign*(500+2*extra))
            self.assertLess(y[:m//2].sum()*sign, 0)
            f = File(m//2, x, y)
            expected = ("constant", sign) if extra else ("candidate", -sign)
            self.assertEqual(predict_complements(f, p, -p, self.rng), expected)
            self.assertEqual(predict_complements(
                f, p, -p, self.rng, product_threshold=5), ("constant", sign))

    def test_unanimous_to_predictor(self):
        m = 10_000
        x = np.arange(m)
        y = np.where(x < 7*m//10, 1, -1)
        draws = [x]*54 + [np.where(x < m//2, x, -1)]
        f = hard_file(x, y, draws, self.rng, rule="unanimous")
        p = np.where(f.left % 2, -1, 1)
        self.assertEqual(predict_complements(f, p, -p, self.rng), ("constant", 1))
        self.assertEqual(predict_complements(
            f, p, -p, self.rng, product_threshold=1)[0], "candidate")
        self.assertEqual(f.count, m//2)
        with self.assertRaises(ValueError):
            predict_complements(f, p, p, self.rng)
        with self.assertRaises(ValueError):
            predict_complements(f, p[:-1], -p, self.rng)
        for v in (0, -1, True, 5.0):
            with self.assertRaises(ValueError):
                predict_complements(f, p, -p, self.rng, product_threshold=v)
        with self.assertRaises(TypeError):
            predict_complements(f, p, -p, None)
        with self.assertRaises(ValueError):
            predict_complements(agreement_file(x, y, [x], self.rng), p, -p, self.rng)

    def test_switch_intervals(self):
        # 8 rows, sum(A)=2, sum(Y)=4, H=1. Probability (2*4)^2/8^3.
        p = np.array([1]*5+[-1]*3)
        with patch("choice._below", side_effect=range(512)) as coin:
            self.assertEqual(sum(_switch(p, 4, 1, self.rng) for _ in range(512)), 64)
            coin.assert_called_with(self.rng, 512)
        for sign in [-1, 1]:
            with patch("choice._below", return_value=511):
                self.assertTrue(_switch(np.ones(8), 8*sign, 1, self.rng))

    def test_bias_subtraction_and_jitter(self):
        m, t = 64, 16
        flags = np.array(([False, True]*15)+[False]*17)
        prim = np.flatnonzero(~flags)
        sec = np.flatnonzero(flags)
        x, a, y = np.arange(m), np.ones(m, dtype=int), np.ones(m, dtype=int)
        y[prim[16:]] = -1
        y[sec[8:]] = -1
        # Primary product sum 0 and secondary product sum 1.
        # Both pilot means 1. mB = 15 * 2/15 = 2.
        w, d = _level_weights(t, m, 1, True)
        self.assertEqual(d[-2], Q(2, 15))
        f = FlaggedFile(len(flags), x, y, flags)
        self.assertEqual(_weighted_score(a, y, prim, sec, w[-2], d[-2]), w[-2]-2)
        with patch("choice._below", side_effect=[0, 0]):
            self.assertEqual(choose_calibrated(f, a, -a, t, self.rng, scale=1), -1)
        # A zero pilot mean removes the correction. Test the last winning
        # ticket and first losing one using the reduced rational denominator.
        y[prim[:4]], y[prim[-4:]] = -1, 1
        z = w[-2]
        self.assertEqual(_weighted_score(a, y, prim, sec, w[-2], d[-2]), z)
        for b in [0, 1]:
            ticket = z.numerator+z.denominator-b
            with patch("choice._below", side_effect=[0, ticket]) as coin:
                self.assertEqual(choose_calibrated(
                    f, a, -a, t, self.rng, scale=1), 2*b-1)
                coin.assert_called_with(self.rng, 2*z.denominator)

    def test_flagged_pipeline_both_decoders(self):
        x = np.arange(80)
        t = 16
        draws = [x]*(t-1)+[np.where(x < 40, x, -1)]
        y = np.where(x % 2, 1, -1)
        with patch("flagged._level", return_value=t-1):
            f = flagged_file(x, y, draws, self.rng)
        self.assertEqual(int(f.secondary.sum()), 31)
        p = np.where(f.left % 2, 1, -1)
        self.assertEqual(p.sum(), 0)
        for branch, sign in product((0, 1), (-1, 1)):
            with patch("choice._below", side_effect=[branch, 0, 0]):
                self.assertEqual(choose_calibrated(
                    f, p*sign, -p*sign, t, self.rng, scale=1), sign)
            with patch("choice._below", side_effect=[0, branch, 0, 0]):
                self.assertEqual(predict_flagged_complements(
                    f, p*sign, -p*sign, t, self.rng,
                    scale=1, product_threshold=10), ("candidate", sign))
        y = np.ones(len(x), dtype=int)
        empty = flagged_file(x, -y, [x]*t, self.rng)
        self.assertEqual(predict_flagged_complements(
            empty, y, -y, t, self.rng, scale=1, product_threshold=1), ("constant", -1))
        self.assertEqual(choose_calibrated(empty, y, -y, t, self.rng, scale=1), -1)

    def test_adjacent_inequality_at_finite_size(self):
        with self.assertRaisesRegex(ValueError, "adjacent"):
            _level_weights(35, 3501, 4, True)

    def test_rejects_bad_mixture_parameters(self):
        x, a = np.arange(80), np.ones(80, dtype=int)
        f = FlaggedFile(40, x, a, np.zeros(40, dtype=bool))
        for t, K in [(8, 100), (0, 1), (True, 1), (16, False), (81, 1)]:
            with self.assertRaises(ValueError):
                choose_calibrated(f, a, -a, t, self.rng, scale=K)
        for bad in (File(40, x, a), FlaggedFile(40, x, a, np.ones(40)),
                    FlaggedFile(80, x, a, x < 16)):
            with self.assertRaises(ValueError):
                choose_calibrated(bad, a, -a, 16, self.rng, scale=1)
        with self.assertRaises(ValueError):
            predict_flagged_complements(f, a, a, 16, self.rng, scale=1,
                                        product_threshold=1)

    def test_flagged_clipping_uses_calibration(self):
        t, m = 16, 64
        x = np.arange(m)
        flags = np.array([False]*32+[True]*15)
        p, y = np.ones(m, dtype=int), np.ones(m, dtype=int)
        y[16:32] = -1
        y[40:47] = -1
        y[47:56] = -1
        # 0 primary sum and +1 secondary sum, both pilot means +1.
        # Calibrating subtracts 2, reversing the outcome at the first ticket.
        self.assertEqual(y.sum(), 0)
        f = FlaggedFile(len(flags), x, y, flags)
        for clip in (False, True):
            with patch("choice._below", side_effect=[0, 0, 0]):
                actual = predict_flagged_complements(
                    f, p, -p, t, self.rng, scale=1, product_threshold=1,
                    clip_excess=clip)
            self.assertEqual(actual, ("candidate", -1 if clip else 1))
        with self.assertRaises(TypeError):
            predict_flagged_complements(f, p, -p, t, self.rng, scale=1,
                                        product_threshold=1, clip_excess="true")
