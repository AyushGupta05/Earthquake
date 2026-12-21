import unittest

import numpy as np

from experiments.step_audit import segment


class TestStep(unittest.TestCase):
    def test_flat_and_ties_and_zero_move(self):
        z = segment([1, 2, 3], [0, 3, 3], [0.5, 2, 1], [0, 2, 3], [True, False, False])
        self.assertEqual((z["ties"], z["moved"]), (1, 2))
        self.assertEqual(z["step"], 0.)
        self.assertEqual(z["derivative"], 0.)
        self.assertEqual(z["high_derivative"], -1.)
        self.assertEqual(z["d_opt"], 0.)
        zero = segment([1], [1], [1], [2], [False])
        self.assertEqual(zero["step"], 0.)
        self.assertEqual(zero["d_opt"], -1.)
        self.assertTrue(np.isnan(zero["delta_high"]))

    def test_median_weights(self):
        r = segment([0, 0, 0], [-4, 1, 1], [-3, -.1, .5], [0, 0, 1], [False, True, True])
        self.assertEqual(r["step"], .75)
        z = segment([0], [-1], [-5], [0], [True])
        self.assertEqual((z["step"], z["delta"]), (1., -1.))

    def test_against_breakpoints(self):
        g = np.random.default_rng(92)
        for n in (1, 2, 7, 30, 100):
            for _ in range(15):
                a, b, y, r = g.integers(-7, 8, (4, n)).astype(float)
                z = segment(a, b, y, r, y >= 2.)
                d = b-a
                ratios = [(t-x)/h for t, x, h in zip(y, a, d) if h]
                steps = np.clip([0., 1., *ratios], 0., 1.)
                losses = [abs(a+s*d-y).mean() for s in steps]
                self.assertAlmostEqual(z["d_opt"], min(losses)-abs(r-y).mean())
                oracle = min(t for t, v in zip(steps, losses) if abs(v-min(losses)) < 1.e-12)
                self.assertAlmostEqual(z["step"], oracle)
                numeric = np.mean((abs(a+1.e-5*d-y)-abs(a-y))/1.e-5)
                self.assertAlmostEqual(z["derivative"], numeric, places=7)

    def test_invalid_input(self):
        for x in ([], [np.nan], [1., 1.], [[1.]]):
            with self.assertRaises(ValueError):
                segment(x, [1.], [1.], [1.], [True])
        with self.assertRaises(ValueError):
            segment([1.], [1.], [1.], [1.], [1])
