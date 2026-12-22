import unittest

import numpy as np

from experiments.strata import Oracle
from experiments.strata_checks import example, gains
from experiments.strata_collapse import allocate, check, estimate, sharp, thresholds


class CollapseTest(unittest.TestCase):
    def test_threshold(self):
        for r in thresholds():
            self.assertAlmostEqual(r["direct"], r["dual"], places=8)
            self.assertEqual(r["p"] > r["threshold"], r["improvement"] > 1.e-8)

    def test_crossing(self):
        q, t, y, w = example()
        q = q+.5
        g = gains(q, t, y, w)
        r = check(q, t, w, g, 1., (y >= t)*1.)
        self.assertAlmostEqual(r["direct"], r["dual"])
        self.assertGreaterEqual(r["bound"]+1.e-9, r["improvement"])
        o = Oracle(q+2., t, w)
        with self.assertRaises(ValueError):
            allocate(o, g, 1., True)
        with self.assertRaises(ValueError):
            estimate(o, g, 1., [0., -1.])

    def test_signed_feasible(self):
        # Signed gain pairs are not cut down to the positive orthant.
        q = np.zeros((2, 3))
        g = np.array([[0., 1., -1.], [0., -.2, -.1]])
        r = check(q, 1., np.ones(2), g, 1., np.ones(2))
        self.assertAlmostEqual(r["common"], .8)
        self.assertAlmostEqual(r["direct"], 1.2)

    def test_translate(self):
        q, t, w, g, a, _ = sharp(2., .4)
        z = check(q, t, w, g, 2., a)
        r = check(q-4., t-4., w*10., g, 2., a)
        for k in z:
            self.assertAlmostEqual(z[k], r[k])
