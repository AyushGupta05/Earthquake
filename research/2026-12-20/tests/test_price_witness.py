import itertools
import unittest
import numpy as np

from experiments.price_witness import PRICES,condition,deficit,feasible,ordered_example,opportunities


class Obstruction(unittest.TestCase):
    def test_costs_and_feasibility(self):
        acts,losses = ordered_example()
        np.testing.assert_array_equal(acts,[[0,0],[1,2],[1,2]])
        np.testing.assert_array_equal(losses,[[8,13],[13,16],[13,27]])
        p = [(.5,2.),(2.,7.),(2.,18.)]
        self.assertFalse(feasible(acts[:,0],p))
        self.assertTrue(feasible(acts[:,1],p))
        for z in (.01,.4,.4999):
            self.assertTrue(feasible([0.,z,z],p))
        self.assertFalse(feasible([0.,.5,.5],p))
        self.assertAlmostEqual(deficit(0.,1.,1.,.5,2.,PRICES["large"]),.5)

    def test_certificate_against_unrestricted_lps(self):
        for trio in PRICES.values():
            self.assertTrue(condition(trio))
            p = list(zip([.5,2.,2.],trio))
            for z in itertools.product((-.2,.2,.5,1.,2.,4.),repeat=3):
                if deficit(*z,.5,2.,trio)>0.:
                    self.assertFalse(feasible(z,p))
        with self.assertRaises(ValueError):
            deficit(0.,1.,1.,.5,2.,(2.,7.,17.))
        self.assertTrue(feasible([0.,.5,.5],[(.5,2.),(2.,7.),(2.,17.)]))

    def test_actual_fits(self):
        # On ordered overlapping inputs an unrestricted cut can represent
        # both optimal actions (0,0) and (2,4) on the doubled scale.
        y = np.array([0.,2.,0.,4.])
        w = np.array([1.,2.,6.,1.])
        a,b = np.array([0.,0.,0.,0.]),np.array([2.,2.,4.,4.])
        held = (a[::2],b[::2])
        _,v,u,report = next(opportunities((a,b),held,4.,y,w))
        self.assertEqual(len(report[1][0]),2)
        np.testing.assert_array_equal(report[1][1],[1.,0.])
        np.testing.assert_array_equal(report[1][0],[1.,0.])
        np.testing.assert_array_equal(v[1][0],[2.,4.])
        np.testing.assert_array_equal(u[1][0],[2.,4.])
