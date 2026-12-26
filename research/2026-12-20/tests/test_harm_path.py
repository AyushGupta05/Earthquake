import unittest
import numpy as np
import pandas as pd
from scipy.optimize import linprog

from experiments.harm_path import along, feasible_interval, harm_limits, match


class TestHarmPath(unittest.TestCase):
    def test_interval(self):
        rng = np.random.default_rng(524)
        for n in range(1,61):
            y,b,a = rng.integers(-5,6,size=(3,n)).astype(float)
            d = a-b
            limit = float(rng.uniform(1.,6.))
            box = feasible_interval(y,b,a,limit)
            I = np.eye(n)
            A = np.block([[d[:,None],-I],[-d[:,None],-I],[np.zeros((1,1)),np.ones((1,n))]])
            for sign,endpoint in ((1,0),(-1,1)):
                q = linprog(np.r_[sign,np.zeros(n)],A,np.r_[y-b,b-y,limit*n],
                            bounds=[(0.,1.)]+[(0.,None)]*n,method="highs")
                self.assertEqual(q.success,box is not None)
                if q.success:
                    self.assertAlmostEqual(q.x[0],box[endpoint],places=9)
        self.assertEqual(feasible_interval([1],[1],[1],0.),(0.,1.))

    def test_harm_thresholds(self):
        rng = np.random.default_rng(317)
        for n in range(1,101):
            r = rng.uniform(0.,2.,n)
            b = r+rng.choice([0.,.05,.1],size=n)
            a = r+rng.uniform(-.25,.75,n)
            limits = [rng.integers(n+1),rng.uniform(0.,n*.05),rng.uniform(.001,.25)]
            for j,alpha in enumerate(harm_limits(b,a,r,*limits)):
                def f(t,eps):
                    d = np.maximum(r-b-t*(a-b),0.)
                    return [(d>1.e-7+eps).sum(),d.sum(),d.max()][j]
                self.assertLessEqual(f(alpha,1.e-12),limits[j]+1.e-10)
                if alpha < 1.-1.e-7:
                    self.assertGreater(f(alpha+1.e-7,0.),limits[j])

    def test_hindsight_interpolation(self):
        r = np.ones(4)
        b = r+np.array([.1,.1,.1,.1])
        a = r+np.array([-.2,-.2,.6,-.1])
        y = np.array([0.,0.,3.,3.])
        v = list(along(y,y>2.,b,a,r,b+.5*(a-b)))
        self.assertTrue(v[-1]["feasible"])
        self.assertAlmostEqual(v[-1]["alpha"],.5,places=8)
        self.assertFalse(v[-1]["advances"])
        self.assertAlmostEqual(v[0]["alpha"],1.)

    def test_relaxed(self):
        options = pd.DataFrame(dict(family=["a","b"],ratio=[1,1],d_MAE=[-1.,0.],
            d_tail=[0.,-1.],n_harm=[0.,2.],mass=[0.,.2],maximum=[0.,.1]))
        target = dict(d_MAE=-.2,d_tail=-.6,n_harm=1,mass=.08,maximum=.1)
        for key,expected in [("mean",-.8),("count",-.5),("mass",-.4),("all",-.4)]:
            z = match(options,target,key)
            self.assertAlmostEqual(z["best"],expected)
            self.assertEqual(z["advances"],key!="mean")
        target["maximum"]=.09
        self.assertAlmostEqual(match(options,target)["best"],0.)
        target["d_MAE"]=-1.01
        self.assertFalse(match(options,target)["feasible"])
