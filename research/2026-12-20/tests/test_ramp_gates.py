import unittest

import numpy as np
from scipy.integrate import quad
from scipy.optimize import isotonic_regression

from experiments.ramp_gates import Decoder,Prices,alphabet,fit,isotonic


class Gates(unittest.TestCase):
    def test_weighted(self):
        rng = np.random.default_rng(318)
        for d in [1,2,3,6,9,15]:
            for _ in range(8):
                price = Prices(-1.,1.2,d)
                x = rng.uniform(-3.,3.,(83,d))
                y,w = rng.normal(size=83),rng.exponential(size=83)
                w[rng.random(size=83)<.2] = 0.
                costs = price(y)*w[:,None]
                code = fit(x,y,price,w,"optimal")
                out = code.predict(x)
                gain = (costs*(np.abs(x-y[:,None])-np.abs(out-y[:,None]))).sum(0)
                self.assertTrue((gain/costs.sum(0)>=-1.e-12).all())
                self.assertTrue((np.diff(out,axis=1)>=0.).all())
                np.testing.assert_allclose(Decoder(price,code.words,"optimal").predict(x),out)
                self.assertTrue((code.words<code.limits).all())
                q = rng.normal(size=x.shape)
                step = rng.uniform(-.03,.03,x.shape)
                a,b = code.predict(q),code.predict(q+step)
                self.assertTrue((np.abs(a-b).max(1)<=np.abs(step).max(1)+1.e-12).all())

    def test_integrate(self):
        pr = Prices(-.3,1.2)
        for d in range(1,10):
            for word in range(2,alphabet(d)):
                s = (word-2)*2
                cap = min(d,s+2)
                def log(z):
                    return d*np.clip((z+.3)/1.5,0.,1.)
                for b,a in [(-5.,5.),(-1.,-.8),(.4,1.6),(.89,.9),(1.4,2.)]:
                    pts = [-.3,1.2,-.3+1.5*s/d,-.3+1.5*cap/d]
                    u = quad(lambda z:min(1.,2.**(log(z)-cap)),b,a,points=pts)[0]
                    v = quad(lambda z:min(1.,2.**(s-log(z))),b,a,points=pts)[0]
                    left,right = pr.split(np.array([b]),np.array([a]),d,word)
                    self.assertAlmostEqual(left.item(),a-u,places=12)
                    self.assertAlmostEqual(right.item(),b+v,places=12)

    def test_the_extremes_and_one_interior(self):
        x = [[1.,0.],[1.,0.]]
        p = Prices(.2,.8,2)
        self.assertEqual(fit(x,[0.,0.],p).words[0],0)
        self.assertEqual(fit(x,[1.,1.],p).words[0],1)
        # Prefer up under p but down under q on different intervals.
        x = [[0.,-1.],[2.,1.]]
        t = fit(x,[0.,1.],p,[1.5,1.])
        self.assertEqual(t.words[0],2)
        out,m = t.predict(x,True)
        np.testing.assert_allclose(out,[[-.5,0.],[1.,1.5]])
        self.assertEqual(m,dict(moves=2,separate=2))

    def test_reject(self):
        p = Prices(.2,.8,2)
        for code in [[3],[-1],[.1],[],[1,2]]:
            with self.assertRaises(ValueError):
                Decoder(p,code)
        for w in [[0,0],[1,-1],[1],[1,np.nan]]:
            with self.assertRaises(ValueError):
                fit([[1,0],[0,1]],[0,0],p,w)
        with self.assertRaises(ValueError):
            Prices(0.,0.)

    def test_projection(self):
        x = np.random.default_rng(99).normal(size=(30,9))
        np.testing.assert_allclose(isotonic(x),[isotonic_regression(t).x for t in x],atol=1.e-12)
