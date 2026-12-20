import unittest
import numpy as np

from experiments.census_sanity import alarms, expand, summary


class Sensitivity(unittest.TestCase):
    def test_expand(self):
        np.testing.assert_array_equal(expand(np.array([False,True,False]),np.array([5,4,4])),
                                      [False,True,True])

    def test_balance(self):
        y = np.array([3.,4.,4.99,5.01,5.1])
        a = np.array([5.,3.99,4.98,4.93,5.3])
        b = np.array([4.,3.94,5.,5.,4.4])
        ev = np.array([1,1,2,2,2])
        alerts,h = alarms(y,a,b,5,ev)
        for row in alerts:
            for field in ("true","false"):
                self.assertEqual(row[field+"_after"]-row[field+"_before"],
                                 row["new_"+field]-row["removed_"+field])
        self.assertEqual(h["high_n"],2)
        self.assertEqual(h["helped"],1)
        self.assertEqual(h["harmed"],1)
        self.assertAlmostEqual(h["event_one_after"],.25)
        self.assertAlmostEqual(h["event_tail_after"],.14)
        res = summary(y,np.array([1,1,2,2,2]),a,b,5.,"label")
        self.assertAlmostEqual(res["high_delta"],(abs(a-y)-abs(b-y))[-2:].mean())
        self.assertEqual(res["high_events"],1)
        self.assertEqual(res["events_helped"],1)
