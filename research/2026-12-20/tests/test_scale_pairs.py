from fractions import Fraction
import unittest

import numpy as np

from experiments.scale_pairs import FACTORS, check, encode, experiments, risks


class TestExact(unittest.TestCase):
    def test_losses_directly(self):
        for a, b in FACTORS:
            z, n = experiments(3, 4, a, b)
            np.testing.assert_array_equal(n, (z > 0).sum(1))
            for profile in ((0, 2, 4), (1, 1, 3)):
                fixed, best = risks(profile, z, a, b)
                eps = 1-Fraction(a, 2*b)
                for i in range(0, len(n), 31):
                    v = [Fraction(0), Fraction(0)]
                    for d, value in zip(profile, z[i]):
                        if not value:
                            continue
                        y = Fraction(int(value), 32*a)
                        for k, f in enumerate((d, max(d, y))):
                            v[k] += eps*f+(1-eps)*(abs(f-y)-y)
                    self.assertEqual([int(fixed[i]), int(best[i])], [x*32*a*b for x in v])

    def test_bit_order_and_rejections(self):
        self.assertEqual(encode([True, False, True, True]), 13)
        z = check(2, 9, 7, 4)
        self.assertEqual(z["pairs"], z["ordered"]+z["disjoint"]+z["conflict"])
        self.assertEqual(z["conflict"], z["two"])
        self.assertEqual(z["three"], 0)
        self.assertGreater(z["conflict"], 0)
        with self.assertRaises(ValueError):
            check(2, 2, 1, 1)
