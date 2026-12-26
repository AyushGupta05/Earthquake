"""Cross-check high ratios and the independent direct LP on generated arrays."""
from fractions import Fraction
from random import Random
from unittest import TestCase

import numpy as np

from experiments import wave_favorable as original
from experiments import wave_favorable_check as check


class SecondaryTests(TestCase):
    def test_exact_rays(self):
        rng = Random(2317)
        self.assertIsNone(check.rays([(3, -4), (-1, 2)]))
        self.assertEqual(check.rays([(2, 0), (-1, -1)]), 2)
        for _ in range(90):
            data = [(rng.randint(-20, 20), rng.randint(-17, 30)) for _ in range(30)]
            self.assertEqual(original.minimum_ratio(data), check.rays(data))

    def test_integer_conversion(self):
        for v in (0, np.nextafter(0., 1.), np.finfo(float).max, -1.3333, 1.e-305):
            self.assertEqual(Fraction(check._scaled(v), 1 << 1074), Fraction(float(v)))

    def test_full_all_and_conflict(self):
        y = np.array([5., 5., 1., 1.])
        seq = np.array([1, 2, 1, 2])
        a = y+[1., 1., 5., 1.]
        b = y+[0., 2.5, 0., 2.]
        models = (a, b, b.copy())
        self.assertEqual(check.high(y[:2], seq[:2], [v[:2] for v in models]), Fraction(1))
        self.assertAlmostEqual(check.direct_lp(y, 5, seq, models), 2.4)
        self.assertEqual(check.direct_lp(y, 5, seq, (a, y, y)), float("inf"))
        self.assertEqual(check.direct_lp(y, 5, seq, (y, a, a)), 1.)
