from itertools import product
from unittest import TestCase

import numpy as np

from experiments.excess_checks import comparisons, moments, radial


class ExactTest(TestCase):
    def test_nonradial_directions(self):
        rows = list(radial(2))
        for r in rows:
            self.assertGreaterEqual(r["min_lower"], -1.e-12)
            self.assertEqual(r["min_upper"] < -1.e-12, r["rule"] in ("rotate", "past_boundary"))

    def test_direct_pair_sums(self):
        values = np.array([np.mean(x) for x in product((-1, 0, 1), repeat=3)])
        def weight(h, a):
            w = np.array([h*(1.-a)/2., 1.-h, h*(1.+a)/2.])
            return np.array([np.prod(w[list(x)]) for x in product(range(3), repeat=3)])
        rows = list(comparisons(3, 1.2, .8, 1.5, -.3))
        law = np.outer(weight(.4, .8), weight(.5, -.3))
        target = -.15
        d = values-target
        v = (.5-target**2)/3.
        c = np.clip(d, -np.sqrt(v), np.sqrt(v))
        first = values[:, None]-c[:, None]+c
        second = first-d
        for key, est in (("clip_control", first), ("clip_excess", second)):
            entry = next(x for x in rows if x["rule"] == key and x["draws"] == 1)
            self.assertAlmostEqual(entry["mse"], np.sum(law*(est-.32)**2), places=12)
            self.assertAlmostEqual(entry["bias"], np.sum(law*(est-.32)), places=12)

    def test_rare_large_panel(self):
        v, w = moments(65536, 9, -.2, 24, .3)
        self.assertAlmostEqual(w, 1., places=12)
        self.assertAlmostEqual(v["direct"][1], (9.-81.*.04/65536)/65536**2, places=16)
        for row in comparisons(128, 20, .25, 20, .25):
            if row["draws"]:
                self.assertAlmostEqual(row["bias"], 0., places=14)
