import itertools
import unittest

import numpy as np
from scipy.optimize import minimize_scalar

from experiments.gain_audit import basic,halves
from experiments.price_core import Market,build
from experiments.projection import UniformBins
from experiments.robust_gain import adverse,action,Gains,Law,optimize


def all_profiles(size):
    unique,inv = np.unique(size,return_inverse=True)
    for sel in itertools.product([0,1],repeat=len(unique)-1):
        choices = np.where(sel,unique[:-1]/unique[1:],1.)
        yield np.cumprod(np.r_[1.,choices])[inv]


class GainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build()

    def test_extreme_profiles(self):
        rng = np.random.default_rng(12)
        for _ in range(40):
            n = rng.integers(3,40)
            size = rng.choice([1,3,41,87,198,810],n)
            levels,idx = np.unique(size,return_inverse=True)
            w,g = rng.random(n),rng.random(n)
            g[1::5] = 0.
            val = rng.normal(size=n)*g
            x,c = adverse(levels,idx,w,g,val,"all")
            self.assertAlmostEqual(np.dot(c,g),1.)
            self.assertAlmostEqual(x,np.dot(c,val))
            worst = max(np.dot(w*p,val)/np.dot(w*p,g) for p in all_profiles(size))
            self.assertAlmostEqual(x,worst,places=11)

    def test_risks_and_planes(self):
        rng = np.random.default_rng(333)
        n = 170
        f = UniformBins(rng.random((n,101)))
        y = rng.uniform(-1,12,n)
        y[:5] = 5.
        w = rng.random(n)
        sizes = rng.choice([1,3,7,22,92,310],n)
        x = rng.uniform(-3,15,(n,8))
        x[:3] = 5.
        for frac in (0.,.5,1.):
            law = Law(f,5.,y,w,sizes,frac)
            c = Market(f,5.,y,w,frac).costs(x)
            m = Gains(law,x,"row")
            for j,v in enumerate(np.eye(x.shape[1])):
                z,d = m.support(v)
                np.testing.assert_allclose(z,c[:,0]-c[:,j],atol=1.e-11)
                np.testing.assert_allclose(d@v,z,atol=1.e-11)
            p = Gains(law,x)
            for _ in range(8):
                v,u = rng.dirichlet(np.ones(x.shape[1]),2)
                a,b = p.support(v)
                np.testing.assert_allclose(a,b@v,atol=1.e-12)
                self.assertTrue((b@u>=p.support(u)[0]-1.e-9).all())
            with self.assertRaises(ValueError):
                action(x,np.ones(x.shape[1]),5.,"open")

    def test_line_versus_direct(self):
        rng = np.random.default_rng(3991)
        for _ in range(15):
            n = 150
            t = 5.
            y = rng.uniform(3.,5.6,n)
            w = rng.random(n)
            size = rng.choice([1,2,6,10,43],n)
            start = y+rng.normal(scale=.33,size=n)-.2
            dx = rng.uniform(.3,.9,n)
            profiles = np.stack(list(all_profiles(size)))*w
            freq = profiles/profiles.sum(1,keepdims=True)
            high = profiles*(y>=t)
            high /= high.sum(1,keepdims=True)
            def cost(s):
                gains = abs(start-y)-abs(start+dx*s-y)
                a,b = (np.einsum("ij,j->i",f,gains).min() for f in (freq,high))
                return -np.sqrt(max(a,0.)*max(b,0.))
            opt = minimize_scalar(cost,method="bounded",bounds=(0.,1.),options={"xatol":1.e-10})
            alternate = max(-cost(v) for v in np.linspace(0.,1.,51))
            target = max(-opt.fun,alternate)
            x = np.column_stack((start,start+dx))
            law = Law(UniformBins(np.ones((n,101))),t,y,w,size,1.)
            ans = optimize(Gains(law,x),limit=100,atol=1.e-8,rtol=1.e-7)
            self.assertGreaterEqual(ans.upper+1.e-8,target)
            self.assertGreaterEqual(ans.score+2.e-6,target)
            self.assertAlmostEqual(ans.score,-cost(ans.weights[1]),places=9)

    def test_joint_gain_even_when_both_experts_fail(self):
        y = np.array([1.,2.,5.,6.])
        f = UniformBins(np.ones((4,101)))
        law = Law(f,5.,y,np.ones(4),np.arange(1,5),1.)
        x = np.column_stack((y-.25,y-1.,y+1.))
        objective = Gains(law,x)
        for weights in np.eye(3)[1:]:
            self.assertTrue((objective.support(weights)[0]<0.).all())
        ans = optimize(objective,atol=1.e-8,rtol=1.e-8)
        self.assertAlmostEqual(ans.score,.25,places=7)
        self.assertAlmostEqual(ans.upper,.25,places=7)

    def test_missing_and_guards(self):
        rng = np.random.default_rng(21)
        y = np.array([1.,2.,3.,4.])
        f = UniformBins(rng.random((4,101)))
        x = basic(f,y,5.)
        empty = Law(f,5.,y,np.ones(4),np.ones(4),1.)
        ans = optimize(Gains(empty,x))
        self.assertTrue(ans.missing)
        np.testing.assert_array_equal(action(x,ans.weights,5.,"open"),y)
        self.assertEqual(list(halves(1,np.zeros(4),y,5.)),[])
        for idx,w,te in halves(1,np.arange(4),y,5.):
            self.assertEqual(len(np.intersect1d(idx,te)),0)
        r = np.array([6.,5.,4.95,4.94,3.95,3.91,1.,.1])
        bank = np.column_stack((r,np.full_like(r,10.),np.full_like(r,-1.)))
        for v in [[.0,.9,.1],[.0,.05,.95]]:
            for mode in ["up","two"]:
                z = action(bank,v,5.,mode)
                for u in [3.95,4.95,5.]:
                    np.testing.assert_array_equal(z>=u,r>=u)
                if mode=="up":
                    self.assertTrue((z>=r).all())
