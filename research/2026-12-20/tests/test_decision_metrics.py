import unittest

import numpy as np
from scipy.stats import t as student

from experiments import decision_metrics as m


class Metrics(unittest.TestCase):
    def test_high_vs_upper_error(self):
        y = np.arange(110., dtype=float)
        a = np.where(y < 100., 0., 101.)
        s = m.Sample(y, 100., np.arange(len(y))//5, np.arange(len(y)))
        row = s.summary(a)
        self.assertEqual(s.support()["high"], 10)
        self.assertEqual(s.support()["high_blocks"], 2)
        self.assertEqual(s.support()["high_events"], 10)
        self.assertAlmostEqual(row["cvar05"], (99+98+97+96+95+.5*94)/5.5)
        self.assertAlmostEqual(row["cvar01"], (99+.1*98)/1.1)
        self.assertAlmostEqual(row["high_cvar05"], 8.)
        self.assertAlmostEqual(row["mae_high"], np.mean(abs(y[-10:]-101.)))
        self.assertEqual((row["hit"], row["false_alarm"]), (10, 0))
        np.testing.assert_allclose(m.upper_errors(np.arange(100.)), [97., 99.])

    def test_brute_delete(self):
        rng = np.random.default_rng(127)
        y = rng.random(500)
        a, b = rng.random(500), rng.random(500)
        group = np.arange(500)**2//7377
        s = m.Sample(y, .65, group, family=8)
        r = s.paired(a, b)
        for suffix, ix in [("", y >= 0.), ("_high", y >= .65)]:
            d = abs(a[ix]-y[ix])-abs(b[ix]-y[ix])
            g = group[ix]
            blocks = np.unique(g)
            vals = np.array([np.mean(d[g != k]) for k in blocks])
            self.assertAlmostEqual(r["delta"+suffix], d.mean())
            self.assertAlmostEqual(r["leave"+suffix], vals.max())
            self.assertAlmostEqual(r["best_leave"+suffix], vals.min())
            self.assertAlmostEqual(r["equal"+suffix], np.mean([d[g == k].mean() for k in blocks]))
            se = vals.std()*np.sqrt(len(blocks)-1)
            self.assertAlmostEqual(r["se"+suffix], se)
            self.assertAlmostEqual(r["family_upper"+suffix],
                                   d.mean()+student.ppf(1-.05/8, len(blocks)-1)*se)
        self.assertEqual(r["harmed"]+r["helped"]+r["unchanged"], sum(y >= .65))

    def test_no_high_or_one_block(self):
        y = np.arange(5.)
        for t in [4., 6.]:
            s = m.Sample(y, t, np.arange(5), family=8)
            r = s.paired(y, y+.2)
            self.assertFalse(r["checkable"])
            self.assertFalse(r["survives"])
            self.assertEqual(r["paired"], t == 4.)
            self.assertTrue(np.isnan(r["leave_high"]))
            self.assertEqual(s.support()["high_blocks"], int(t == 4.))
            self.assertEqual(np.isnan(s.summary(y)["mae_high"]), t == 6.)

    def test_exact_criteria(self):
        self.assertTrue(m.passes(0., -1.e-20))
        self.assertFalse(m.passes(1.e-20, -1.e-6))
        self.assertFalse(m.passes(-1., 0.))
        y = np.array([1., 2., 3., 4.])
        s = m.Sample(y, 3., np.arange(4), family=8)
        a, b = y.copy(), y.copy()
        b[2:] += 1.e-9
        row = s.paired(a, b)
        self.assertTrue(row["paired"] and row["survives"])
        self.assertFalse(row["f32_pass"])
        self.assertFalse(s.paired(a, a)["paired"])
        a[0] = np.nan
        with self.assertRaises(ValueError):
            s.paired(a, b)

    def test_cluster_support(self):
        y = np.r_[np.zeros(10), 1., 1., 1.]
        group = np.r_[np.arange(10), 21, 21, 22]
        event = np.arange(13)
        a = np.r_[np.zeros(12), -1.]
        b = np.r_[np.zeros(10), -1., -1., 0.]
        s = m.Sample(y, 1., group, event)
        r = s.paired(a, b)
        self.assertTrue(r["paired"])
        self.assertFalse(r["survives"])
        self.assertEqual(r["leave_high"], 1.)
        self.assertEqual(r["equal_high"], 0.)
        self.assertAlmostEqual(r["event_high"], -1./3)
