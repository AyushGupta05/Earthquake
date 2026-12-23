import unittest

import numpy as np

from experiments import decision_diagnostics as study


class CutoffChecks(unittest.TestCase):
    def test_break_even(self):
        y = np.array([-1., -1., 0., 0., 1.])
        group = np.array([0, 1, 2, 2, 3])
        a, b = y+[1., 2., 0., 0., 1.], y+[0., 0., 1., 1., 0.]
        r = study.change(y, group, 0., a, b)
        self.assertAlmostEqual(r["delta"], .4)
        self.assertAlmostEqual(r["delta_high"], -1/3)
        self.assertAlmostEqual(r["below"], 1.5)
        self.assertEqual(r["at_cutoff"], 2)
        self.assertEqual(r["cutoff_blocks"], 1)
        self.assertAlmostEqual(r["at_contribution"], -2/3)
        self.assertTrue(r["changed_high_sign"])
        self.assertAlmostEqual(r["below_limit"], .5)
        self.assertAlmostEqual(r["break_even"], 9/11)
        self.assertTrue(np.isnan(study.change(y, group, 0., b, a)["break_even"]))

    def test_empty_strata(self):
        y = np.arange(5.)
        r = study.change(y, y, 4., y, y)
        self.assertEqual(r["above"], 0)
        self.assertIsNone(r["changed_high_sign"])
        self.assertTrue(np.isnan(r["above_mean"]))
        self.assertEqual(r["above_contribution"], 0.)
        self.assertEqual(study.change(y, y, 2.5, y, y)["at_cutoff"], 0)
        for t in (-1., 7., np.nan):
            with self.assertRaises(ValueError):
                study.change(y, y, t, y, y)
        with self.assertRaises(ValueError):
            study.change(y, y, 3., y, y[:2])

    def test_shares(self):
        a = np.arange(5.)
        points = {name:a for name in (*study.METHODS, *study.RULES)}
        points["P268"] = a+1.
        plan = dict(method="P274", mode="distance", first="price_0", second="anchor",
                    beta=.25, price_share=.75)
        info = dict(selection=[plan], risk=[dict(method=k, selected="pool") for k in study.RULES],
                    count=len(a))
        r = study.usage(info, points)
        self.assertTrue(r["uses_distribution"])
        self.assertEqual(r["distribution_share"], .75)
        self.assertEqual(r["changed_point"], 5)
        self.assertEqual(r["changed_crps"], 0)
        with self.assertRaises(ArithmeticError):
            study.usage(info, {**points, "pareto":a+1.})
        plan["price_share"] = .25
        with self.assertRaises(ValueError):
            study.usage(info, points)
