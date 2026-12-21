import itertools
import unittest

import numpy as np

from experiments.field_core import Grid,Problem,build,native,valid
from experiments.field_fit import train,constant,score,support
from experiments.field_audit import run_pair


def tables(b):
    vals = [range(min(i,j),max(i,j)+1) for i in range(b+1) for j in range(b+1)]
    for x in itertools.product(*vals):
        z = np.reshape(x,(b+1,b+1))
        if (np.all(z[:-1,:]<=z[1:,:]) and np.all(z[:,:-1]<=z[:,1:])
                and np.all(z[1:,1:]<=z[:-1,:-1]+1)):
            yield z


class Fields(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            native()
        except RuntimeError:
            build()

    def test_all_tables(self):
        rng = np.random.default_rng(7732)
        for b in [1,2,3]:
            options = np.stack(list(tables(b)))
            grid = Grid(0,1,b)
            for n in (1,4,19):
                x = rng.uniform(0,b,size=(n,2))
                y = rng.uniform(-.5,b+.5,size=n)
                y[0] = 1. 
                m = Problem(x,y,rng.uniform(.1,2.,size=n),1.,grid)
                gains = np.array([m.gain(z) for z in options])
                for price in (0.,.5,.721,1.):
                    lo,hi,gain = m.optimize(price)
                    val = gains[:,0]*(1-price)+price*gains[:,1]
                    self.assertAlmostEqual(gain,val.max(),places=10)
                    best = options[val>=val.max()-1.e-10]
                    np.testing.assert_array_equal(lo,best.min(0))
                    np.testing.assert_array_equal(hi,best.max(0))
                path = train(m)
                actual = support(gains)[-1]
                self.assertGreaterEqual(path.stats["upper"]+1.e-8,actual)
                self.assertLessEqual(path.stats["lower"],actual+1.e-8)
                self.assertGreaterEqual(score(m.gain(path.table))+1.e-8,path.stats["lower"])

    def test_exact_real_loss_and_contraction(self):
        rng = np.random.default_rng(7727)
        grid = Grid(-1.,.3,2)
        x = rng.uniform(-1.,-.4,(200,2))
        x[:3] = [[-1.,-.4],[-.4,-.4],[-1.,-1.]]
        y = rng.uniform(-1.,-.4,len(x))
        values,index,w = grid.split(x,y)
        u,v,z = values.T
        for tab in tables(2):
            pred = grid.apply(tab,x)
            loss = np.bincount(index,weights=w*.3*np.abs(tab[u,v]-z))
            np.testing.assert_allclose(loss,np.abs(pred-y),atol=2.e-14)
            d = np.abs(pred[:,None]-pred)
            self.assertLessEqual(np.max(d-np.abs(x[:,None]-x).max(2)),1.e-12)
        with self.assertRaises(ValueError):
            valid([[0,2],[1,1]])
        with self.assertRaises(ValueError):
            grid.units([-1.1])

    def test_extreme_price(self):
        x = np.array([[0.,1.],[2.,2.]])
        m = Problem(x,[1.,2.],[1.,1.],2.,Grid(0.,1.,2))
        low = m.optimize(.5)[0]
        high = m.optimize(.9)[0]
        end = m.optimize(1.)[0]
        self.assertTrue(np.all(low<=high))
        self.assertLess(end[0,1],high[0,1])
        self.assertEqual(m.optimize(1.)[1][0,1],1.)

    def test_no_information(self):
        x = np.ones((5,2))
        m = Problem(x,np.ones(5),np.ones(5),4.,Grid(0.,1.,5))
        self.assertFalse(m.support)
        result = train(m)
        self.assertTrue(result.stats["abstain"])
        np.testing.assert_allclose(result.apply(x)["field"],x[:,0])
        with self.assertRaises(ValueError):
            Problem(x,np.ones(5),np.ones(5),1.2,Grid(0.,1.,5))

    def test_endpoint_identity(self):
        grid = Grid()
        pair = np.random.default_rng(7).uniform(-.55,9.55,(200,2))
        pair[:4] = [[-1.,10.],[.719,.719],[10.,2.873],[4.1,4.10000000001]]
        z = np.broadcast_to(np.arange(111)[:,None],(111,111))
        np.testing.assert_array_equal(grid.apply(z,pair),pair[:,0])
        np.testing.assert_array_equal(grid.apply(z.T,pair),pair[:,1])
        pilot = np.ones((3,2))
        null = train(Problem(pilot,np.ones(3),np.ones(3),5.))
        np.testing.assert_array_equal(null.apply(pair)["field"],pair[:,0])

    def test_sweep_constant_and_budget(self):
        rng = np.random.default_rng(34)
        for _ in range(4):
            x = rng.uniform(0.,3.,size=(60,2))
            y = x.mean(1)+rng.normal(scale=.4,size=60)
            m = Problem(x,y,rng.uniform(size=60),2.,Grid(0.,1.,3))
            alpha = constant(m)
            def obj(g):
                return score(m.ref-m.cost(x[:,0]+g*(x[:,1]-x[:,0])))
            self.assertGreaterEqual(obj(alpha)+1.e-11,max(obj(g) for g in np.linspace(0,1,101)))
            tiny = train(m,budget=3)
            big = train(m)
            self.assertLessEqual(tiny.stats["queries"],3)
            self.assertLessEqual(big.stats["lower"],tiny.stats["upper"]+1.e-9)

    def test_pair_application(self):
        x = np.array([[.1,.3],[.2,.4],[.4,.3],[.7,.7]])
        out,path = run_pair(x,[.3,.5,.2,.7],np.ones(4),.5,x[::-1])
        np.testing.assert_allclose(path.grid.apply(path.table,x),out["field"][::-1],atol=1.e-11)
        self.assertTrue((out["common"]<=x[::-1].max(1)).all())
