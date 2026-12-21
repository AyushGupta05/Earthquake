import unittest

import numpy as np
import pandas as pd
from scipy.integrate import quad

from experiments.exchange_numeric import (assess, balanced, compare, estimates, observed, panels, posterior,
                                          scores, select, trial)
from experiments.ird_split import REPEATS
from experiments.projection import UniformBins


class ExchangeRegression(unittest.TestCase):
    def test_integrated_risk_contrasts(self):
        f = UniformBins([[.2,.5,.3],[.1,.1,.8],[1.,0.,0.]],lower=-.5,width=1.)
        q = np.array([[.1,-.1,1.,3.7],[-1.,1.5,2.,2.4],[1.,0.,4.,-1.]])
        t = .7
        actual = posterior(f,q,t)
        for i,x in enumerate(q):
            for j,pred in enumerate(x):
                for axis,s in enumerate((f.lower,t)):
                    value = 0.
                    for b,m in enumerate(f.p[i]):
                        a = b+f.lower
                        if a+1.>s:
                            value += m*quad(lambda z: abs(x[0]-z)-abs(pred-z),
                                            max(s,a),a+1.,points=[x[0],pred])[0]
                    self.assertAlmostEqual(actual[i,axis,j],value,places=11)
        self.assertFalse(actual[-1,1].any())

    def test_subsample_ties(self):
        seq = np.repeat(np.arange(170),1+np.arange(170)%3)
        out = list(panels(seq,REPEATS[0],2))
        self.assertEqual(len(out),17)
        for j in range(0,16,2):
            ix,iy = out[j][2],out[j+1][2]
            self.assertTrue(set(ix)<=set(iy))
            self.assertEqual(np.unique(seq[ix]).size,32)
            self.assertEqual(np.unique(seq[iy]).size,128)
            self.assertEqual(len(ix),np.isin(seq,seq[ix]).sum())
        self.assertEqual(len(out[-1][2]),len(seq))

    def test_empty_cases_and_unconditional_target(self):
        y = np.array([.2,.4,.8,1.,.3,.7])
        g = np.array([1,1,3,4,5,6])
        q = np.column_stack((np.ones(6),np.zeros(6),y-.01))
        h = y>=.8
        empty = estimates(y,g,q,np.ones(6),4.,np.zeros((6,2,3)))[0]
        self.assertEqual(select(empty["P145_observed"]),(2,2,0.))
        self.assertEqual(select(np.array([[0.,-1.],[0.,0.]])),(0,0,0.))
        actual = estimates(y,g,q,np.ones(6),.8,np.zeros((6,2,3)))[0]
        self.assertAlmostEqual(actual["P145_observed"][1,2],
                               (abs(y[h]-1.)-.01).sum()/6.)
        out = list(assess(actual,y,h,q))
        r = next(v for v in out if v["method"]=="P145_observed")
        self.assertAlmostEqual(r["mse_high"],0.)
        a = {v["method"]:v for v in assess(empty,y,np.zeros(6,bool),q)}
        self.assertAlmostEqual(a["P145_observed"]["loss"],.006)
        self.assertAlmostEqual(a["reference"]["tail"],0.)
        self.assertAlmostEqual(a["P145_observed"]["mse_high"],0.)

    def test_aggregation_both_orientations(self):
        y = np.r_[0.,1.,2.,3.,4.,np.tile([1.,2.,3.],40),-1.,2.,5.]
        x = np.random.default_rng(19).uniform(size=(3,len(y),101))
        train,cal,test = np.arange(5),np.arange(5,125),np.arange(125,128)
        tiny = np.arange(len(y))
        sample = [("32",0,np.arange(32))]
        rows = []
        for sign in [1,-1]:
            for seed in REPEATS:
                run = list(trial(x,sign,.95,y,train,cal,test,tiny,sample))
                self.assertEqual(len(run),9)
                self.assertTrue(all(v["n_high"]==1 and v["cal_high"]==0 for v in run))
                rows.extend(dict(seed=seed,dataset="toy",family="group",**v) for v in run)
        out = scores(pd.DataFrame(rows))
        self.assertEqual(len(out),36)
        self.assertEqual(out.n.sum(),216)
        summary = compare(out)
        self.assertTrue((summary.both_support==2).all())
        self.assertTrue((summary.directions==2).all())
        self.assertTrue((summary[summary.method=="P145_observed"].obs_passes==0).all())

    def test_direct_loss(self):
        q = np.array([[2.,4.],[1.,.0],[.5,4.5]])
        y = np.array([3.,3.,4.5])
        target = observed(y,y>=3.5,q)
        np.testing.assert_allclose(target,[[0.,1.],[0.,4./3.]])

    def test_family_weight(self):
        v = pd.Series([True,True,True,False,True],
                      index=pd.Index(["a","a","a","b","b"],name="family"))
        valid = np.array([True,True,True,True,False])
        self.assertEqual(balanced(v,valid),.5)
        self.assertEqual(balanced(v,~valid),1.)
        self.assertTrue(np.isnan(balanced(v,valid&~valid)))
