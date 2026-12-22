import unittest

import numpy as np

from experiments.label_spectrum import ranked, TailMixture
from experiments.label_spectrum_checks import allocation, examples, menus, replace


class TestChecks(unittest.TestCase):
    def test_nonlinear_loss_counterexample(self):
        h = TailMixture([.75], [1.])
        z = np.linspace(0., 1., 257)
        pure = max(ranked([4., (1.+y)**2], [.5, .5], h)-ranked([0., y*y], [.5, .5], h)
                   for y in z)
        split = ranked([4., 1., 4.], [.5, .25, .25], h)-ranked([0., 0., 1.], [.5, .25, .25], h)
        self.assertAlmostEqual(pure, 10./3.)
        self.assertAlmostEqual(split, 11./3.)

    def test_each_condition(self):
        cases = list(examples())
        by = {(e["spectrum"], e["test"]):e["coefficient"] for e in cases[:10]}
        self.assertGreater(by["convex_drop", "A"], 0.)
        self.assertLess(by["convex_drop", "B"], 0.)
        self.assertAlmostEqual(by["positive_floor", "A"], 0.)
        self.assertGreater(by["positive_floor", "B"], 0.)
        self.assertLess(max(e["error"] for e in cases), 1.e-12)

    def test_sharp_opposing_pair(self):
        for e in list(examples())[10:-1]:
            self.assertAlmostEqual(e["coefficient"], 1.-e["h"]/e["m"], places=9)
            self.assertAlmostEqual(e["random"], e["optimum"], places=11)

    def test_scenarios(self):
        for j in range(12):
            self.assertLess(replace(j)["error"], 1.e-10)
            self.assertLess(allocation(j, j < 3)["error"], 1.e-10)
            e = menus(j)
            self.assertLessEqual(e["mixed"], e["best"]+1.e-10)
