import unittest

import numpy as np

from experiments.cut_gates import build,empiric,weighted,MarketCuts
from experiments.price_core import Market,build as core
from experiments.price_frontier import endpoints
from experiments.projection import UniformBins


class GeneralCuts(unittest.TestCase):
    def test_continuous_sweep(self):
        rng = np.random.default_rng(679)
        for _ in range(140):
            a,b,y = np.round(rng.normal(size=(3,40)),1)
            w = rng.random(len(y))
            w[::7] = 0
            got = empiric(a,b,y,w)
            def loss(c):
                return w@np.abs(np.where(a>b,np.clip(c,b,a),a)-y)
            exact = min(map(loss,np.concatenate((a,b,y))))
            self.assertAlmostEqual(loss(got),exact,places=11)
        self.assertEqual(empiric([1],[2],[1],[1]),-np.inf)

    def test_positive_monotone_ratios_and_incident_intervals(self):
        rng = np.random.default_rng(6813)
        for i in range(75):
            d,n = int(rng.integers(1,13)),int(rng.integers(10,90))
            y = rng.integers(-3,4,n).astype(float)
            x = rng.normal(size=(n,d))*2.
            k = np.sort(rng.uniform(-1,1,d))
            price = np.exp(y[:,None]*k)*(1.+(y[:,None]**2))
            w = rng.uniform(0.,1.,n)
            w[2::6] = 0.
            op = weighted(x,y,price,w,"gap" if i%2 else "optimal")
            z = op.predict(x)
            diff = (np.abs(z-y[:,None])-np.abs(x-y[:,None]))*w[:,None]
            self.assertLess((diff*price).sum(0).max(),1.e-8)
            if d>1:
                self.assertLess((diff[:,:-1]*price[:,1:]).sum(0).max(),1.e-8)
            self.assertTrue(np.all(np.diff(op.predict(rng.normal(size=(384,d))),axis=1)>=0.))

    def test_order_is_required(self):
        # Constant covariates. The left forecast 1 and right forecast 0 are
        # unique best actions for the two unordered prices.
        y = np.array([0.,1.])
        x = np.array([[1.,0.],[1.,0.]])
        bad = np.array([[1.,2.],[2.,1.]])
        with self.assertRaises(ValueError):
            weighted(x,y,bad)
        with self.assertRaises(ValueError):
            weighted(x,[1.,1.],bad[::-1])
        for a in np.linspace(0.,1.,101):
            self.assertGreater(max(1.-a,a),.49)

    def test_messages_separated(self):
        # K+1 incompatible laws on the same K score pairs. No ordered
        # rule meeting both requirements can differ on these comparisons.
        for n in range(1,8):
            q = 4.
            j = np.arange(n)
            a,b = 3.*j+1.,3.*j
            x = np.column_stack((a,b))
            weights = np.column_stack((np.ones(n),q**(2*j)))
            mass = q**(-j)
            for split in range(n+1):
                y = np.where(j<split,a,b)
                z = weighted(x,y,weights,mass).predict(x)
                loss = np.abs(z-y[:,None])*weights*mass[:,None]
                old = np.abs(x-y[:,None])*weights*mass[:,None]
                self.assertTrue(np.all(loss.sum(0)<=old.sum(0)+1.e-9))
                np.testing.assert_array_equal(z[:,0]>b+.5,j<split)
                np.testing.assert_array_equal(z[:,1]>b+.5,j<split)


class PriceCuts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        core()
        build()

    def test_exact_three_state_risks(self):
        rng = np.random.default_rng(687)
        for repetition in range(110):
            n,d = int(rng.integers(3,130)),int(rng.integers(1,10))
            f = UniformBins(rng.random((n,101)))
            y = rng.uniform(-1.,12.,n)
            y[0] = 5.
            w = rng.random(n)
            w[1::4] = 0.
            m = Market(f,5.,y,w,[0.,.35,1.][repetition%3])
            x = rng.uniform(-1.,12.,(n,d))
            x[1::5] = 5.
            edge = np.r_[0.,np.sort(rng.choice(np.linspace(0.,1.,8),d-1)),1.]
            for spec,grid in (("gap",()),("optimal",(-1,1,2.1,5,5.01,6,9))):
                op = MarketCuts(m,x,edge,spec,grid)
                z = op.predict(x)
                np.testing.assert_array_equal(z,op.calibration)
                diff = endpoints(m.costs(z)-m.costs(x),edge)
                self.assertLessEqual(diff.max(),1.e-10)
                hold = rng.uniform(-3.,11.,(200,d))
                unseen = op.predict(hold)
                self.assertTrue((np.diff(unseen,axis=1)>=0).all())
                np.testing.assert_array_equal(unseen,op.portable().predict(hold))
                np.testing.assert_array_equal(op.predict(np.sort(hold)),np.sort(hold))

    def test_literal_pair(self):
        rng = np.random.default_rng(688)
        for _ in range(60):
            n = 100
            x = rng.uniform(-1.,10.,(n,2))
            f = UniformBins(rng.random((n,101)))
            y,w = rng.uniform(0.,8.,n),rng.uniform(0.,1.,n)
            m = Market(f,5.,y,w,.55)
            s = rng.random()
            op = MarketCuts(m,x,[0,s,1],extra=(3,4,6))
            cuts = np.r_[-np.inf,op.grid,np.inf]
            v = np.where(x[:,0,None]>x[:,1,None],
                         np.clip(cuts,x[:,1,None],x[:,0,None]),x[:,1,None])
            cost = np.array([1.-s,s])@m.costs(v)
            self.assertAlmostEqual(cost[op.index[0]],cost.min(),places=10)

    def test_pure_high_tie(self):
        x = np.array([[4.,2.],[3.,1.]])
        m = Market(UniformBins(np.ones((2,101))),5.,[1.,2.],[1.,1.],0.)
        op = MarketCuts(m,x,[0,1,1])
        self.assertGreaterEqual(op.index[0],1)
        np.testing.assert_array_equal(op.predict(x)[:,0],x[:,0])
