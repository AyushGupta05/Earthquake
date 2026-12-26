import unittest

import numpy as np

from experiments.direction_average import local, minimum_mean, primal, reduced, table_program
from experiments.direction_floor import Market
from experiments.direction_floor_prices import PROPOSALS
from experiments.direction_segments import TREE


class AverageTests(unittest.TestCase):
    def exercise(self,m,p,s,cap=0.):
        val,x=reduced(m,p,s,cap)
        self.assertAlmostEqual(val,table_program(m,p,s,cap),places=8)
        cost,gain=primal(m,p,s,x)
        self.assertLessEqual(cost,cap+1.e-8)
        self.assertAlmostEqual(gain,val,places=8)
        return val

    def test_separation_between_average_and_uniform(self):
        m=Market([0.,1.],[.9,.1])
        self.assertAlmostEqual(m.floor(.05),1./17.)
        self.assertAlmostEqual(minimum_mean(m,.1,.05),.5)
        self.assertAlmostEqual(self.exercise(m,.1,.05),9./17.)

    def test_unrestricted_high_proposals_reduce_to_uniform(self):
        m=Market([0.,.3,.55,1.],[.6,.2,.1,.1])
        p=.06
        for s in (0.,.015,m.mean-p):
            self.assertAlmostEqual(minimum_mean(m,p,s),0.)
            self.assertAlmostEqual(self.exercise(m,p,s,-s/2),m.floor(s,s/2),places=8)

    def test_shared_ones_and_perfect_information(self):
        m=Market([0.,.1,.8,1.],[4.,1.,1.,2.])
        self.assertAlmostEqual(self.exercise(m,.125,m.mean,-.8*m.mean),1.)
        s=m.mean-.04
        self.assertGreaterEqual(self.exercise(m,.125,s)+1.e-8,m.floor(s))

    def test_perfect_saving_on_small_high_mass(self):
        m=Market([0.,1.],[.5,.5])
        self.assertEqual(minimum_mean(m,1.e-17,m.mean),1.)
        _,gain=primal(m,1.e-17,m.mean,[0.,1.,0.,1.])
        self.assertEqual(gain,1.)
        with self.assertRaises(ValueError):
            minimum_mean(Market([0.],[1.]),1.e-17,0.)

    def test_unsupported_mass_or_saving(self):
        m=Market([0.,1.],[.9,.1])
        for p,s in [(0.,.05),(.11,0.),(.07,.12),(.1,np.nan)]:
            with self.assertRaises(ValueError):
                minimum_mean(m,p,s)

    def test_eligibility_ties_and_high_outside_gate(self):
        b=np.r_[np.zeros(8),.5,.5]
        y=np.r_[1.1,np.zeros(7),.1,1.2]
        points={TREE:b,**{key:b+.05 for key in PROPOSALS}}
        rows=list(local("audit","small",3,y,1.,points))
        self.assertEqual(len(rows),4*len(PROPOSALS))
        for r in rows:
            if r["group"]=="top10":
                self.assertEqual(r["eligible"],2)
                self.assertEqual(r["eligible_high"],1)
                self.assertAlmostEqual(r["available_fraction"],.5/1.8)
                self.assertAlmostEqual(r["weighted_high"],.5)
            else:
                self.assertEqual(r["eligible_high"],2)
                self.assertAlmostEqual(r["available_fraction"],1.5/1.8)
