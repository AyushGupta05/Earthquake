import unittest

import numpy as np
from scipy.optimize import linprog

from experiments.lattice import thresholds
from experiments.price_core import Market,bracket,build
from experiments.price_frontier import (enrich,endpoints,game,project_menu,score_at,
                                          support_path,target)
from experiments.price_projection import ordered_costs
from experiments.projection import UniformBins


class FrontierTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build()

    def test_analytic_risk_and_support(self):
        rng = np.random.default_rng(5542)
        f = UniformBins(rng.random((231,60)),lower=-1.25,width=.2)
        w = rng.uniform(.4,1.5,f.n)
        w /= w.sum()
        y = rng.uniform(-1.,9.,f.n)
        t = 4.9
        y[:4] = t
        x = rng.uniform(-2.,11.,size=(f.n,12))
        x[:4] = t
        for mass in (0.,.5,1.):
            market = Market(f,t,y,w,mass)
            low,high = thresholds(f,x,t)
            delta = np.abs(x-y[:,None])-np.abs(y[:,None]-t)
            m = np.sum(w[:,None]*(mass*delta+(1.-mass)*(low+high)),axis=0)
            h = np.sum(w[:,None]*(mass*delta*(y>=t)[:,None]+(1.-mass)*high),axis=0)
            np.testing.assert_allclose(market.costs(x),[m,h/market.prior],atol=1.e-11)
            a = rng.dirichlet(np.ones(x.shape[1]))
            b = market.support(x,a,.05)
            z = np.sum(a*x,axis=1)
            np.testing.assert_allclose(b.actual,market.costs(z[:,None])[:,0],atol=1.e-11)
            grad = []
            for loc in range(len(a)):
                eps = np.eye(len(a))[loc]*1.e-6
                g1 = market.support(x,a+eps,.05).smooth
                g2 = market.support(x,a-eps,.05).smooth
                grad.append((g1-g2)/(2.e-6))
            np.testing.assert_allclose(np.array(grad).T,b.gradient,rtol=1.e-5,atol=1.e-7)
            for _ in range(10):
                mix = rng.dirichlet(np.ones(len(a)))
                bound = np.sum(b.lower()*mix,axis=1)
                self.assertTrue((bound<=market.support(x,mix).actual+1.e-10).all())
            with self.assertRaises(ValueError):
                market.costs(x[:-1])
            with self.assertRaises(ValueError):
                market.support(x,a[:-1])

    def test_pava_kernel(self):
        rng = np.random.default_rng(569)
        for d in range(1,17):
            low = np.exp(rng.normal(size=d))
            high = low*np.sort(np.exp(rng.normal(size=d)))
            x = rng.normal(size=(91,d))
            x[:10].sort(axis=1)
            t = rng.normal()
            a = bracket(x,t,low,high)
            np.testing.assert_allclose(a,ordered_costs(x,t,low,high),atol=1.e-11)
            np.testing.assert_array_equal(x[:10],a[:10])
        with self.assertRaises(ValueError):
            bracket(x,t,high,low)

    def test_game(self):
        p,q,lo,hi = game([[0.,-2.],[1.,3.]])
        self.assertAlmostEqual(hi,0.)
        self.assertAlmostEqual(lo,0.)
        self.assertAlmostEqual(p[0],1.)
        self.assertAlmostEqual(q[0],1.)
        p,q,lo,hi = game([[2.,-1.],[-1.,2.]])
        self.assertAlmostEqual(lo,.5)
        self.assertAlmostEqual(hi,.5)
        np.testing.assert_allclose(p,q,atol=1.e-10)
        _,_,lo,hi = game([[.1,.1]])
        self.assertAlmostEqual(lo,hi)

    def test_hull(self):
        rng = np.random.default_rng(58)
        for _ in range(20):
            risk = rng.normal(size=(2,35))
            risk[:,4:6] = risk[:,2:3]
            act,edge = support_path(risk)
            for s in (edge[:-1],edge[1:],.5*(edge[:-1]+edge[1:])):
                val = score_at(risk,s)
                np.testing.assert_allclose(val.min(1),val[np.arange(len(s)),act],atol=1.e-10)

    def test_full_certificate(self):
        rng = np.random.default_rng(742)
        for count in range(6):
            n,d = 19,6
            x = rng.random((n,d))+np.linspace(0.,.8,d)
            y = rng.uniform(0.,1.4,n)
            t = 1.
            y[:2] = 1.65
            w = rng.uniform(.4,2.,n)
            w /= w.sum()
            f = UniformBins(np.ones((n,21)))
            design = Market(f,t,y,w,1.)
            env = enrich(design,x,budget=12,maxiter=42)
            free = env.values(x)
            np.testing.assert_allclose(design.costs(free),env.risk,atol=1.e-11)
            menu,_,info = project_menu(design,free,env)
            z = menu.predict(free,t)
            self.assertTrue((np.diff(z,axis=1)>=-1.e-11).all())
            excess = endpoints(design.costs(z)-env.risk,env.edge)
            self.assertLessEqual(excess.max(),info["linear_excess"]+1.e-9)
            # A completely independent LP solves the full convex class
            # at both seen and unseen prices. No derivative is reused.
            gap = np.max(env.price_error()/target(env.edge))
            for s in np.unique(np.r_[env.edge,np.linspace(0.,1.,12)]):
                costs = w*((1.-s)+s*(y>=t)/design.prior)
                opt = linprog(np.r_[np.zeros(d),costs],A_ub=np.vstack((
                       np.column_stack((x,-np.eye(n))),np.column_stack((-x,-np.eye(n))))),
                       b_ub=np.r_[y,-y],A_eq=np.r_[np.ones(d),np.zeros(n)][None,:],
                       b_eq=[1.],bounds=(0.,None),method="highs")
                self.assertTrue(opt.success)
                best = opt.fun-np.sum(costs*abs(y-t))
                at = max(0,min(np.searchsorted(env.edge,s)-1,len(env.weights)-1))
                original = (1.-s)*env.risk[0,at]+s*env.risk[1,at]
                actual = np.sum(costs*(abs(z[:,at]-y)-abs(y-t)))
                self.assertGreaterEqual(original,best-1.e-8)
                self.assertLessEqual(original-best,gap*target(s)+1.e-8)
                self.assertLessEqual(actual-best,gap*target(s)+info["linear_excess"]+1.e-8)
