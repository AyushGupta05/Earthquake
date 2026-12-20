import unittest

import numpy as np

from experiments.orbit import orbit_action, orbit_interval


class OrbitTest(unittest.TestCase):
    def test_sharp(self):
        t = 4.
        pts = np.array([[3.,4.,5.,6.],[2.,5.,2.,8.]])
        low,high = orbit_interval(pts,t)
        for y in np.linspace(t,12.,201):
            avg = np.mean(abs(pts-y),axis=0)
            self.assertTrue((abs(low-y)<=avg+1.e-10).all())
            self.assertTrue((abs(high-y)<=avg+1.e-10).all())
        self.assertTrue((abs(high+.001-t)>np.mean(abs(pts-t),axis=0)).all())
        self.assertTrue((abs(low-.001-12)>np.mean(abs(pts-12),axis=0)).all())

    def test_randomized_risk(self):
        gen = np.random.default_rng(57)
        bins = gen.exponential(size=(80,12))
        bins /= bins.sum(1,keepdims=True)
        r = gen.uniform(low=-.42,high=.58,size=(6,len(bins)))
        a,credit = orbit_action(bins,r,.18,ratio=1.2)
        self.assertGreater(credit.sum(),0)
        x = -.55+(np.arange(1200)+.5)*.001
        excess = abs(a[:,None]-x)-np.mean(abs(r[:,:,None]-x),axis=0)
        # Exact worst density reallocation on a fine discretization.
        ix = np.argsort(-excess,axis=1)
        p = np.take_along_axis(np.repeat(bins/100.,100,axis=1),ix,axis=1)
        u = np.minimum(1/2.2,p.cumsum(1))
        q = p/1.2 + (1.2-1/1.2)*np.diff(u,prepend=0.,axis=1)
        np.testing.assert_allclose(q.sum(1),1.)
        value = (q*np.take_along_axis(excess,ix,axis=1)).sum(1)
        self.assertLess(value.max(),2.e-5)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            orbit_interval(np.full((1,3),np.nan),2.)
        with self.assertRaises(ValueError):
            orbit_action(np.ones((2,4)),np.ones((2,3)),2.)
