import itertools
import unittest

import numpy as np

from experiments.report_audit import diagnostic
from experiments.report_evidence import (CUSHION,combined_folds,factors,intercept,logmean,
                                         signed,solve,stakes,tables)
from experiments.stop_policy import build,native


def brute(group,d,bound,s):
    g,c,_,_,_ = tables(group,d,bound)
    slopes,start = stakes(c)
    n = len(d)
    one = s[:,0,None]<=s[:,0]
    three = np.all(s[:,None,:]<=s[None,:,:],axis=2)
    val = np.inf
    for raw in itertools.product(range(3),repeat=n):
        k = np.array(raw)
        if ((k[:,None]==0)&one&(k>0)).any() or ((k[:,None]<=1)&three&(k==2)).any():
            continue
        x = np.bincount(g,weights=d[np.arange(n),k])
        val = min(val,logmean(factors(x,slopes,start)))
    return val


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            native()
        except RuntimeError:
            build()

    def test_exhaustive(self):
        rng = np.random.default_rng(718)
        for n in (2,4,6):
            for _ in range(8):
                group = rng.integers(0,4,size=n)
                d = rng.integers(-4,5,size=(n,3)).astype(float)
                s = rng.integers(0,3,size=(n,2))
                b = np.maximum(1.,d.max(1))
                val = brute(group,d,b,s)
                got = solve(group,d,b,{"s":s}).combined()
                self.assertLessEqual(got["adaptive_low"],val+1.e-9)
                self.assertGreaterEqual(got["adaptive_high"],val-1.e-9)

    def test_intercept_and_null(self):
        cap = np.array([1.,3.,4.,100.])
        slopes,initial = stakes(cap)
        np.testing.assert_allclose(initial.mean(axis=1),1.)
        self.assertTrue((initial*(1.-CUSHION)+1.e-13>=slopes[:,None]*cap).all())
        self.assertGreater(initial[-1,-1],1.)
        # Conditional expected costs need only sum to zero over groups.
        total = 0.
        for bits in itertools.product([-1.,1.],repeat=len(cap)):
            x = np.array([.2,-1.,1.5,-.7])+.5*np.asarray(bits)
            total += np.exp(logmean(factors(x,slopes,initial)))/16.
        self.assertLessEqual(total,1.+1.e-10)
        with self.assertRaises(ValueError):
            intercept(cap,1.)

    def test_nested(self):
        rng = np.random.default_rng(851)
        r,q = rng.normal(size=(2,17,3))
        y = rng.normal(size=17)
        for t in (None,-.3,.7):
            prev = np.full_like(r,-np.inf)
            for step in (1.e-8,.1,.3,1.):
                d,b = signed(r,q,y,t,step)
                self.assertTrue((prev<=d+1.e-12).all())
                expected = (np.abs(r+step*(q-r)-y[:,None])-np.abs(r-y[:,None]))/step
                if t is not None:
                    expected[y<t] = 0.
                np.testing.assert_allclose(d,expected,atol=1.e-7)
                self.assertTrue((d.max(axis=1)<=b+1.e-13).all())
                prev = d

    def test_zero_harm_and_ties(self):
        x = np.ones((10,3))
        s = {"x":x[:,:2]}
        for y,expected in [(np.ones(10),0.),(np.full(10,3.),np.inf)]:
            d,b = signed(x,2*x,y,2.)
            ans = solve(np.arange(10),d,b,s).combined()
            self.assertEqual(ans["adaptive_low"],expected)
        # At all fixed deadlines the gain is strong. A monotone user can reverse it.
        d = np.tile([[.25,-1.,-1.],[-1.,.25,-1.]],(100,1))
        s = {"x":np.tile([[1.,1.],[0.,0.]],(100,1))}
        ans = solve(np.arange(200),d,np.ones(200),s).combined()
        self.assertGreater(ans["worst_fixed"],np.log(20.))
        self.assertLess(ans["adaptive_high"],0.)

    def test_cross_fit(self):
        r = np.zeros((10,3))
        g = np.arange(10)
        s = {"x":r[:,:2]}
        folds = g%5
        z = list(diagnostic(r,r+.2,np.ones(10),g,s,.5,folds))
        self.assertEqual(len(z),4)
        self.assertTrue(np.isnan(z[1]["adaptive_high"]))
        with self.assertRaises(ValueError):
            list(diagnostic(r,r,np.ones(10),g//2,s,.5,folds))
        with self.assertRaises(ValueError):
            combined_folds([])
        with self.assertRaises(ValueError):
            solve(g,r,np.ones(10),s,common=[1.])
        with self.assertRaises(ValueError):
            solve(g,r,np.ones(10),{})
        with self.assertRaises(ValueError):
            signed(r,r,np.ones(10),step=0.)
