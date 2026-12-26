import unittest
from fractions import Fraction as Q

import numpy as np

from experiments import continuum, miss_budget
from experiments.continuum_oracle import forecast
from experiments.miss_examples import exact


def setUpModule():
    for impl in (continuum, miss_budget):
        if not impl.LIB.exists() or impl.LIB.stat().st_mtime < impl.SOURCE.stat().st_mtime:
            impl.build()


class CloseExpiry(unittest.TestCase):
    def check_curves(self, rows, allowances):
        probe = np.array([8.3, 8.45, 8.6, 8.9, 9.1])
        data = np.array(rows, float).T
        previous = probe
        for eta in allowances:
            drops, _ = exact(rows, eta)
            target = np.array([float(forecast(drops, Q(1, 2), Q(z), Q(z)+Q(1, 2))) for z in probe])
            curves = [miss_budget.train(*data, float(eta))[0]]
            if eta == 0:
                curves.append(continuum.train(*data)[0])
            for curve in curves:
                result = curve.predict(probe, probe+.5)
                np.testing.assert_allclose(result, target, rtol=0., atol=1.e-11)
                self.assertTrue(np.all(result >= previous-1.e-11))
                previous = result

    def test_one_step_gap_needs_a_reset_even_when_fit_output_rounds_down(self):
        x = Q(33, 4)
        self.check_curves([(8, 9, 7, 1, 1), (x, x+Q(1, 2**49), 7, 1, 1)], [0])

    def test_relaxation_cannot_reduce_predictions(self):
        x = Q(33, 4)
        d = Q(1, 2**49)
        # One stationary row provides extra credit until x+1/8.
        rows = [(7, 8, 6, 4, 1), (8, 8, x+Q(1, 8), 50, 1),
                (x, x+d, 7, 1, 1), (x+Q(1, 4), x+Q(1, 4)+d, 7, 1, 1)]
        self.check_curves(rows, [0, Q(1, 100), Q(1, 40)])

    def test_short_simultaneous_entrants_and_overlapping_exits(self):
        x = Q(33, 4)
        d = Q(1, 2**49)
        for positive in (1, 2, 3):
            for negative in (1, 2, 3):
                rows = [(8, 9, 7, 2, 1), (x, x+positive*d, 10, 2, 2),
                        (x, x+negative*d, 7, 1, 1)]
                self.check_curves(rows, [0, Q(1, 4)])
