import unittest

import numpy as np

from experiments.anchored import Anchored
from experiments.pricing import choose, price
from experiments.projection import UniformBins
from experiments.two_sided import Signed, constrained_price


class SignedTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(712)
        self.n = 50
        self.f = UniformBins(rng.uniform(size=(self.n, 101)))
        self.r = np.r_[3.95, rng.uniform(1.,7.,self.n-1)]
        self.q = rng.uniform(.1,.9,self.n)
        self.t = 6.

    def test_zero_harm_endpoint(self):
        a = Signed(self.f, self.r, self.t, self.q, 1.21, 1., 0)
        plain = Anchored(self.f, self.r, self.t, self.q, 1.21)
        for k in (0.,.4,1.,5.):
            x = a.action(k)
            np.testing.assert_allclose(x, choose(plain, k), atol=1.e-11)
            np.testing.assert_allclose(a.costs(x), plain.costs(x), atol=1.e-11)

    def test_nominal_changes_vs_quadrature(self):
        a = Signed(self.f,self.r,self.t,self.f.prob(self.r),1.,1.,.5)
        samples = np.linspace(-.55,9.55,101001)
        step = samples[1]-samples[0]
        y = samples[1:]-.5*step
        move = (a.floor + a.cap)*.5
        move[::2]=a.floor[::2]
        c,g,h = a.signed_costs(move)
        for i in range(self.n):
            w = np.repeat(self.f.p[i]/1000.,1000)
            d = abs(move[i]-y)-abs(self.r[i]-y)
            self.assertAlmostEqual((d*w).sum(),c[i],places=7)
            self.assertAlmostEqual((np.minimum(0., d)*(y>=6)*w).sum(),g[i],places=7)
            self.assertAlmostEqual((np.maximum(0., d)*(y>=6)*w).sum(),h[i],places=7)

    def test_price_and_global_minimum(self):
        a = Signed(self.f,self.r,self.t,self.q,1.13,1.03,.25)
        for k in (0.,.01,.3,1.,10.):
            x = choose(a,k)
            self.assertTrue(np.array_equal(x>=3.95,self.r>=3.95))
            c,p = a.costs(x)
            for w in np.linspace(0.,1.,61):
                u,v = a.costs((a.floor+w*(a.cap-a.floor)).clip(a.floor,a.cap))
                self.assertTrue(np.all(c+k*p<=u+k*v+1.e-10))
        k, cheapest, cost = price(a, np.ones(self.n), .25)
        self.assertTrue(cost<=.75*cheapest+1.e-9)
        self.assertGreater(k,0)
        self.assertLess(cheapest,0)

    def test_feasible_joint_cost_and_high_improvement(self):
        a = Signed(self.f,self.r,self.t,self.q,1.13,1.03,.05)
        w = np.random.default_rng(2).uniform(.5,2.,self.n)
        start = np.maximum(a.action(0.),a.r)
        base, goal = [np.average(v,weights=w) for v in a.costs(start)]
        k, cheapest, cost = constrained_price(a,w,.25)
        c, h = [np.average(v,weights=w) for v in a.costs(a.action(k))]
        self.assertLessEqual(h, goal+1.e-10)
        self.assertLessEqual(c, .75*cheapest+1.e-10)
        self.assertAlmostEqual(c, cost, places=10)
        self.assertLessEqual(cheapest, base+1.e-8)
        self.assertGreater(k, 0.)
        self.assertIsNone(constrained_price(a,w,.25,cap=1.e-12))


if __name__=="__main__":
    unittest.main()
