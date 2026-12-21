"""P110. Check the target envelope including an empty support and a mass reversal."""
import unittest

import numpy as np

from experiments.ordered_movement import calibrate
from experiments.shift_audit import diagnose


class AuditTests(unittest.TestCase):
    def test_reversal_from_mass(self):
        a, b, w = np.zeros(2), np.array([3., 2.]), np.ones(2)
        table = calibrate(a, w, b, [8., -1.], w, 5.)[0]
        data = diagnose(table, a, b, w, np.zeros(3), np.array([3., 2., 2.]), np.full(3, 5.))
        row = data[16]
        self.assertEqual(row["high"], 3)
        self.assertEqual(row["extra"], -.5)
        self.assertEqual(row["worst"], .5)
        self.assertEqual(row["ordered_deficit"], .5)
        self.assertEqual(row["mass_limit"], .5)

    def test_no_opportunity(self):
        x = np.ones(5)
        table = calibrate(x, x, x, x, x, 6.)[0]
        rows = diagnose(table, x, x, x, x, x+1., x)
        self.assertTrue(all(row["high_mass"] == row["extra"] == row["worst"] == 0. for row in rows))

    def test_random_transfers(self):
        rng = np.random.default_rng(1104)
        for _ in range(24):
            a = rng.uniform(1., 4., 122)
            b = rng.uniform(1., 6., len(a))
            weights = rng.uniform(.1, 3., len(a))
            cap = np.maximum(a, np.minimum(np.minimum(b, 5.), a+1.))
            op = calibrate(a, cap, b, rng.uniform(1., 7., len(a)), weights, 5.)[0]
            r, v = rng.uniform(1., 6., (2, 17))
            rows = diagnose(op, a, b, weights, r, v, rng.uniform(1., 7., len(r)))
            self.assertTrue(all(row["extra"] >= -row["worst"]-1.e-10 for row in rows))
            self.assertTrue(all(row["ordered_deficit"] <= row["mass_limit"]+1.e-10 for row in rows))
