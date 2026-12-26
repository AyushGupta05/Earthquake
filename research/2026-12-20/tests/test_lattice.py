import itertools
import unittest

import numpy as np

from experiments.lattice import (SCALE, Costs, Rule, layers, frontier, lower, first_list,
                                 second_list, select)
from experiments.projection import UniformBins


def enumerate_rules(m,n):
    paths = [np.array(x[::-1]) for x in itertools.combinations_with_replacement(range(n+2),m+1)
              if 0<x[-1] and x[0]<=n]
    for a,b in itertools.product(paths,repeat=2):
        if (a>=b).all():
            yield Rule(np.stack([a,b]))


def explicit(a,b,t,rule):
    def predict(x,y):
        v = np.r_[x,y,t]
        u = [s for s in v if np.count_nonzero(y>=s)>=rule.boundary[int(t>=s),np.count_nonzero(x>=s)]]
        return max(u)
    return np.array([predict(x,y) for x,y in zip(a,b)])


class TestLattice(unittest.TestCase):
    def test_exhaustive_support(self):
        rng = np.random.default_rng(214)
        for m,n in [(1,1),(1,2),(2,2),(3,1)]:
            rules = list(enumerate_rules(m,n))
            for mult in [0,1,1,1,1,1,999999]:
                lo,h = rng.integers(-3,4,size=(2,2,m+1,n+1))*mult
                lo[0] = abs(lo[0])
                h[1] = -abs(h[1])
                z = Costs(lo,h)
                complete = [z.score(r) for r in rules]
                f = frontier(z)
                self.assertEqual([p.pair for p in f],[p.pair for p in lower(complete)])
                for x,y in [(1,0),(17,3),(0,1),(9999999,3121)]:
                    win = z.optimize(x,y)
                    def key(p):
                        return x*p.mean+y*p.high,p.high,p.mean
                    best = min(map(key,complete))
                    self.assertEqual(key(win),best)
                    correct = [p.rule for p in complete if key(p)==best]
                    np.testing.assert_array_equal(win.rule.boundary,np.min([v.boundary for v in correct],axis=0))

    def test_layer_integration(self):
        rng = np.random.default_rng(712)
        y = rng.choice([-.1,.1,.75,1.25],size=23)
        w = rng.uniform(.5,4,len(y))
        w /= w.sum()
        a,b = np.sort(rng.normal(size=(2,len(y),2)),axis=2)
        t=.75
        z = layers(a,b,t,w,y)
        for p,x in zip(first_list(z),a[:,::-1].T):
            np.testing.assert_array_equal(p.rule.issue(a,b,t),x)
        base = second_list(z)[0]
        r = b[:,-1]
        for rule in enumerate_rules(2,2):
            value = rule.issue(a,b,t)
            np.testing.assert_array_equal(value,explicit(a,b,t,rule))
            loss = abs(y-value)-abs(y-r)
            p = z.score(rule)
            self.assertAlmostEqual((p.mean-base.mean)/SCALE,w@loss,places=11)
            self.assertAlmostEqual((p.high-base.high)/SCALE,w@(loss*(y>=t)),places=11)

    def test_predictive_integrals(self):
        rng = np.random.default_rng(155)
        f = UniformBins(rng.random((31,6)),lower=-.2,width=.6)
        t = .9
        w = np.linspace(0,1,f.n)
        y = np.full(f.n,t)
        a,b = np.sort(rng.uniform(-2,4,(2,f.n,3)),axis=2)
        z = layers(a,b,t,w,y,f,0.)
        r = first_list(z)[0]
        def expected(pt):
            x = pt.rule.issue(a,b,t)
            out = np.zeros((2,len(x)))
            def primitive(v):
                return (v-x)*abs(v-x)/2.
            for j in range(f.k):
                start = f.lower+j*f.width
                end = start+f.width
                mid = min(end,max(start,t))
                out[0] += f.p[:,j]*(primitive(end)-primitive(start))/f.width
                out[1] += f.p[:,j]*(primitive(end)-primitive(mid))/f.width
            return out@w/w.sum()
        for p in frontier(z):
            delta = (np.array(p.pair)-r.pair)/SCALE
            np.testing.assert_allclose(delta,expected(p)-expected(r),atol=1.e-11,rtol=0.)

    def test_product_and_jensen(self):
        rng = np.random.default_rng(236)
        for _ in range(80):
            y = rng.normal(size=41)
            a,b = np.sort(rng.normal(size=(2,len(y),6)),axis=2)
            t = rng.normal()
            z = layers(a,b,t,np.ones(len(y)),y)
            r = second_list(z)[4]
            f = frontier(z)
            decision = select(f,r)
            m,h = np.asarray([p.pair for p in f]).T/SCALE
            grid = np.linspace(min(m),max(m),5001)
            achieved = (r.mean/SCALE-grid).clip(min=0.)*(r.high/SCALE-np.interp(grid,m,h)).clip(min=0.)
            self.assertGreaterEqual(float(decision.product/SCALE**2)+1.e-12,achieved.max())
            change = abs(y-r.rule.issue(a,b,t))-abs(y-decision.issue(a,b,t))
            self.assertGreaterEqual(change.mean()+1.e-10,float(decision.gain/SCALE))
            self.assertGreaterEqual((change*(y>=t)).mean()+1.e-10,float(decision.high_gain/SCALE))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            layers([[0]],[[1]],.5,[0.],[1.])
        with self.assertRaises(ValueError):
            layers([[2,0]],[[1]],.5,[1.],[1.])
        with self.assertRaises(ValueError):
            Costs(np.zeros((2,2,2),int),np.ones((2,2,2),int))
        with self.assertRaises(ValueError):
            Rule(np.zeros((2,2),int)).indicators(1)
