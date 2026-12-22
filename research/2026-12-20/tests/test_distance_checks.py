import unittest
import numpy as np

from experiments import distance_checks as dc


class DistanceChecks(unittest.TestCase):
    def test_pairs_and_calibration(self):
        rows = list(dc.finite(3))
        self.assertEqual(len(rows), 7)
        self.assertTrue(all(v["pairs"] == 35**2 and v["identity"] < 1.e-12 for v in rows))
        with self.assertRaises(ValueError):
            list(dc.finite(0))

    def test_atomic(self):
        x = [-1., 0., 1.]
        p, q = [1., 0., 0.], [0., 1., 0.]
        a = dc.pair(x, p, q, 1.)
        self.assertEqual((a["crps"], a["delta"], a["regret"]), (1., 2., 1.))
        b = dc.pair(x, q, p, 1.)
        self.assertEqual((b["crps"], b["delta"], b["regret"]), (1., 5., 2.))
        self.assertEqual(dc.pair(x, q, q, .5)["delta"], 0.)
        with self.assertRaises(ValueError):
            dc.pair(x, p, [0., .1, 0.], 1.)

    def test_critical_power(self):
        for mode in dc.POWERS:
            np.testing.assert_equal(dc.rate(np.array([0., 1.]), mode), [0., 1.])
            self.assertEqual(dc.bound(0., mode), 0.)
        for negative in (False, True):
            row = dc.transfer(8, .5, negative)
            self.assertAlmostEqual(row["crps"], .01**2*8/256.)
            self.assertGreater(row["regret"], 0.)
            self.assertEqual(row["issued"] > 0., negative)
        with self.assertRaises(ValueError):
            dc.rate(-.3, .5)

    def test_examples(self):
        rows = list(dc.cases())
        self.assertEqual(len(rows), 121)
        for row in rows:
            self.assertGreater(row["regret"], 0.)
            if row["mode"] == "signed":
                self.assertGreater(row["regret"], .05)
            else:
                self.assertGreater(row["crps"], 0.)


if __name__ == "__main__":
    unittest.main()
