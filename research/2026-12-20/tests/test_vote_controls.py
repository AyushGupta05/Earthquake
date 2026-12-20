import unittest
import numpy as np
from experiments.vote_controls import retain,measure


class Comparisons(unittest.TestCase):
    def test_boundaries(self):
        levels = [3.95,4.,4.95,5.]
        a = np.array([1.,3.95,4.,4.89,4.95,5.,6.])
        b = np.array([7.,8.,2.,1.,5.,4.,7.])
        c = retain(a,b,levels)
        for q in levels:
            np.testing.assert_array_equal(a>=q,c>=q)
        self.assertGreaterEqual(c.min(),1.)
        self.assertEqual(c[-1],b[-1])
        np.testing.assert_array_equal(retain(a,c,levels),c)
        with self.assertRaises(ValueError):
            retain(a,b.astype("f4"),levels)

    def test_all_references(self):
        y = np.array([1.,2.,5.])
        base = {s:np.zeros((3,1)) for s in ("mix","pool","eqdgr","P49")}
        base["pool"] = y[:,None]
        rows = measure("test","prefix",y,base,{"correct":y[:,None]},5)
        self.assertTrue(bool(rows.pass_mix.iloc[0]))
        self.assertFalse(bool(rows.all_three.iloc[0]))
        self.assertEqual(rows.high_pool.iloc[0],0.)
