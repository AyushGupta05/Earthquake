import itertools
import unittest

import numpy as np

from experiments.cost_lists import bracket,learn,learn_experts
from experiments.landmark import PRICES
from experiments.landmark_cut import build
from experiments.projection import UniformBins


class CostTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build()

    def test_all_outcomes_near_landmark(self):
        x = np.array(list(itertools.product([-3.,-1.,0.,1.,2.],repeat=6)))
        result = bracket(x,0.)
        self.assertTrue((np.diff(result,axis=1)>=0.).all())
        for y in [-4.,-3.,-2.,-1.,-1.e-7,0.,.5,1.,1.5,2.,3.]:
            w = PRICES if y>=0 else np.ones(len(PRICES))
            for p in (1.,1.5,2.):
                diff = abs(result-y)**p-abs(x-y)**p
                self.assertLessEqual(np.sum(w*diff,axis=1).max(),1.e-9)
            for sign in (-1.,1.):
                for u in (0.,.2,1.,1.3):
                    diff = np.maximum(sign*(result-y)-u,0.)-np.maximum(sign*(x-y)-u,0.)
                    self.assertLessEqual(np.sum(w*diff,axis=1).max(),1.e-9)

    def test_inner_folds_and_controls(self):
        rng = np.random.default_rng(467)
        f = UniformBins(rng.uniform(size=(500,101)))
        t = 5.
        x = rng.normal(size=(f.n,8))
        r = f.quantile(.5)
        y = 4.5+x[:,1]+.1*rng.normal(size=f.n)
        group = np.arange(f.n)//4
        w = rng.uniform(.4,3.,size=f.n)
        trained,a,raw,h = learn_experts(f,r,t,x,y,w,group)
        other = y.copy()
        other[group==0] = 8.
        _,aa,bb,hh = learn_experts(f,r,t,x,other,w,group)
        for before,after in ((aa,a),(bb,raw),(hh.p,h.p)):
            np.testing.assert_array_equal(before[group==0],after[group==0])
        rule,logs = learn(a,raw,r,t,w,y,h)
        pts = rule.predict(*trained.predict(f,x,t),r,t)
        self.assertEqual(set(pts),{v["method"] for v in logs})
        self.assertTrue((pts["P23_up"]>=r).all())
        for edge in (3.95,4.95,5.):
            np.testing.assert_array_equal(pts["P23_two"]>=edge,r>=edge)
        with self.assertRaises(ValueError):
            trained.predict(f,x,6.)
