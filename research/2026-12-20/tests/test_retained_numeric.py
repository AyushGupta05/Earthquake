import unittest

import numpy as np
import pandas as pd

from experiments.retained_numeric import OLD, SIMPLE, compare, decisions


class NumericProfile(unittest.TestCase):
    def test_small_cutoff(self):
        a = np.r_[0., 1.5, .25, 2.]
        b = np.r_[2., 5., .5, 1.]
        y = np.r_[4., 1.9, 1., -1.]
        o, d = decisions(a, b, y, 1.6, a, b)
        self.assertGreater(d["fraction"], .99)
        np.testing.assert_allclose(o["P124"], [1., 1.6, .5, 2.], atol=1.e-6)
        np.testing.assert_allclose(o["cap25"], [.25, 1.6, .5, 2.])
        np.testing.assert_allclose(o["half"], [.5, 1.55, .375, 2.])

    def test_zero_gain(self):
        a = np.linspace(1., 4., 20)
        q, d = decisions(a, a+.2, a-.1, 7., a[:3], a[:3]+1.)
        self.assertTrue(d["degenerate"])
        np.testing.assert_array_equal(q["P124"], a[:3])

    def test_bounds(self):
        a = np.array([1., 1.2])
        with self.assertRaises(ValueError):
            decisions(a, a, a, 0., a, a)
        with self.assertRaises(ValueError):
            decisions(a[:1], a, a, 5., a, a)

    def test_reconciliation(self):
        def make(names):
            return pd.DataFrame([dict(dataset="task", family="f", incumbent="pool", direction="high",
                method=name, n=40, high=2, passed=True, material=True, both=True, harmful=0,
                d_MAE=-.01, d_tail=-.5 if name == "P124" else -.1, CVaR99=-.05) for name in names])
        old = {k: make((*SIMPLE, *names)) for k, names in OLD.items()}
        main = make((*SIMPLE, "P124", "accuracy", "flat", "cap25", "flat_accuracy"))
        all_rows = pd.concat(compare(main, old))
        self.assertEqual(len(all_rows), 13)
        self.assertTrue(all_rows.wins.all())
        main.loc[main.method == "half", "d_MAE"] = .02
        with self.assertRaises(AssertionError):
            list(compare(main, old))
