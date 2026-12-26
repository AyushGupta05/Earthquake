import unittest

import numpy as np

from experiments.ordered_regret import scan, segment
from experiments.regret_checks import breakpoints, table
from experiments.ordered_regret_audit import selected, records
from experiments.ordered_regret_checks import trial, example


class TestOrderedRegret(unittest.TestCase):
    def test_independent(self):
        rng = np.random.default_rng(717)
        for i in range(31):
            row = trial(rng, i)
            self.assertLess(row["excess"], 1.e-8)
            self.assertLess(row["outside"], 1.e-7)
            self.assertLessEqual(row["line"], 1.e-7)
            self.assertLessEqual(row["universal"], 1.e-7)
            self.assertLessEqual(row["irregular"], 1.e-7)

    def test_three_atom_reversal(self):
        for k in (2, 3, 4, 5):
            t = example(6, k, .001, .001)
            self.assertGreater(t["observed"], .49 if k == 2 else .99)
            self.assertLess(t["gap"], 1.e-6)
        # Centers at -2,0,1 on an integer grid. Price increase equalizes
        # the special scenario at the two extreme outcomes.
        p = np.zeros((1, 5, 4))
        p[0, :, 2] = [.425, .60, 0., .5, .5]
        p[0, 2, 0] = .55
        p[0, :, 3] = 1.-p[0].sum(axis=1)
        x = scan(p, [1], [1., 11./9.])
        self.assertGreater(x[0, 0, 0, 0, 2], 2.4)
        self.assertAlmostEqual(x[0, 0, 1, 0, 2], 2.)

    def test_negative_exponent_on_line(self):
        p = np.array([.8755, .0995, .025])
        q = np.array([0., .4725, .5275])
        laws = np.array([p, .75*p+.25*q, q])
        x = np.array([-100., -1., 10.])
        def solve(w):
            r = table(x, laws, np.array([w, 1., 1.]), .5, -1., np.ones(3))
            return breakpoints(x, r, lambda z: np.sort(z)[-2:].sum())
        self.assertGreater(solve(.1255/.8755)[0], 1.)
        self.assertLess(solve(.99*.1255/.8755)[1], 0.)

    def test_axes(self):
        p = np.zeros((3, 5, 8))
        p[0, :, 0] = 1.
        p[1, :, -1] = 1.
        p[2, :, [0, -1]] = .5
        z = scan(p, [0, 4, 8], [1., 256.])
        self.assertEqual(z.shape, (3, 3, 2, 2, 3))
        self.assertTrue((z[0] == 0.).all())
        self.assertTrue((z[1] == 7.).all())
        self.assertTrue((z[2, :, 0] == 0.).all())
        self.assertTrue((z[2, 1, 1] == 7.).all())

    def test_data_roles(self):
        a = selected("chile", "pilot", 1, 3, 3456)
        b = selected("chile", "pilot", 1, 3, 3456)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(len(np.unique(a)), 2048)
        np.testing.assert_array_equal(selected("chile", "pilot", 1, 3, 11), np.arange(11))
        p = np.zeros((1, 5, 101))
        p[:, :, 55] = 1.
        rows = list(records(p, "pilot", "chile", 1, 3))
        self.assertEqual(len(rows), 13*2*2*3)
        self.assertEqual(sum(x["primary"] for x in rows), 12)
        self.assertFalse(sum(x["count"] for x in rows))
        self.assertEqual(rows[0]["before"], 5.)
        self.assertEqual(rows[0]["after"], 5.)

    def test_bad_data(self):
        with self.assertRaises(ValueError):
            scan(np.ones((2, 4, 11)), [5], [1.])
        with self.assertRaises(ValueError):
            scan(np.ones((2, 5, 11)), [12], [1.])
        with self.assertRaises(ValueError):
            scan(np.zeros((2, 5, 11)), [3], [1.])
        with self.assertRaises(ValueError):
            segment(np.ones((2, 5)), np.zeros((2, 5)))
