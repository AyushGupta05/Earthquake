from itertools import combinations_with_replacement
import unittest

import numpy as np
from scipy.optimize import linprog

from experiments.order_audit import Envelope,from_calibration
from experiments.projection import UniformBins
from experiments.quantile_rule import calibration


def brute(score,cost,loss):
    idx=np.searchsorted(-np.unique(score)[::-1],-score)
    positions=np.array(list(combinations_with_replacement(range(idx.max()+2),cost.shape[1])))[:,::-1]
    mask=idx[None,:,None]<positions[:,None,:]
    x=np.sum(cost*mask,axis=(1,2))
    z=np.sum(loss*mask,axis=(1,2))
    return x,z,mask


def randomized(x,z,b):
    a=linprog(-z,A_ub=x[None,:],b_ub=[b],A_eq=np.ones((1,len(x))),b_eq=[1.],
              bounds=(0.,1.),method="highs")
    if not a.success:
        raise AssertionError(a.message)
    return -a.fun


class EnvelopeTests(unittest.TestCase):
    def test_ideal_and_randomized_bounds(self):
        rng=np.random.default_rng(92478)
        for _ in range(42):
            n,k=rng.integers(2,8),rng.integers(1,6)
            q=rng.integers(n,size=n)
            bill=rng.uniform(.01,.6,size=(n,k))*rng.integers(2,size=(n,k))
            cost=rng.uniform(-2.,2.,size=(n,k))*bill
            base=-rng.random()
            a=Envelope(q,bill,cost,base)
            x,z,_=brute(q,bill,cost)
            for slope in [0.,.5,1.]:
                v=a.support(slope)
                self.assertAlmostEqual(v.excess-slope*v.bill,max(z-slope*x))
            for r in [.0,.21,.5,.93,1.]:
                b=r*x.max()
                e=a.boundary(budget=b)
                expected=base+randomized(x,z,b)
                self.assertAlmostEqual(e.upper,expected,places=8)
                self.assertAlmostEqual(e.lower,expected,places=8)
                self.assertAlmostEqual(e.slope*b+e.intercept,expected,places=8)
                target=r*max(z)
                if target>=max(z)-1.e-12:
                    target=max(z)+.1
                e=a.boundary(loss=base+target)
                expected=x.max() if target>=max(z) else -randomized(-z,-x,-target)
                self.assertAlmostEqual(e.upper,expected,places=8)
                self.assertAlmostEqual(e.lower,expected,places=8)
                self.assertLessEqual(e.slope*e.lower+e.intercept,base+target+1.e-8)

    def test_fractional_tables_with_atoms(self):
        rng=np.random.default_rng(33)
        for _ in range(28):
            n=6
            f=UniformBins(rng.random((n,101)))
            r=rng.uniform(2.,5.5,n)
            c=calibration(f,r,5.,n=4)
            y=np.round(rng.uniform(2.,6.,n),1)
            w=rng.random(n)+.2
            w/=w.sum()
            env=from_calibration(c,y,w)
            b=c.prices*c.sizes*w[:,None]
            x,_,mask=brute(c.score,b,np.zeros_like(b))
            v=rng.dirichlet(np.ones(len(mask)))
            policy=np.einsum("n,nij->ij",v,mask.astype(float))
            point=r+c.free+(policy*c.sizes).sum(1)
            observed=w@(abs(y-point)-abs(y-r))
            bound=env.boundary(budget=v@x)
            self.assertLessEqual(observed,bound.upper+1.e-10)
            for j in (0,len(x)//2,len(x)-1):
                action=r+c.free+(mask[j]*c.sizes).sum(1)
                self.assertLessEqual(w@(abs(action-y)-abs(r-y)),env.boundary(budget=x[j]).upper+1.e-9)

    def test_budget_zero_and_errors(self):
        e=Envelope([0,1],[[0.],[0.]],[[0.],[0.]],-.2)
        self.assertEqual(e.boundary(loss=-.1).upper,0.)
        self.assertEqual(e.boundary(budget=0.).upper,-.2)
        with self.assertRaises(ValueError):
            e.boundary(budget=0.,loss=0.)
        with self.assertRaises(ValueError):
            e.boundary(loss=-.3)
        with self.assertRaises(ValueError):
            Envelope([0],[[0.]],[[1.]])


if __name__=="__main__":
    unittest.main()
