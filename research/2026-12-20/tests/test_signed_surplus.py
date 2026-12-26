import unittest

import numpy as np
from scipy.optimize import linprog

from experiments.projection import UniformBins
from experiments.quantile_rule import calibration, apply
from experiments.signed_surplus import aggregate, optimize
from experiments.surplus_rule import bands, floor, kink


def lp(cost, constraints, rhs, bounds):
    result = linprog(cost,A_ub=constraints,b_ub=rhs,bounds=bounds,method="highs")
    if not result.success:
        raise AssertionError(result.message)
    return result.fun


def reference(f, x, c, budget):
    m, k = x.shape
    gain = np.kron(np.tril(np.ones((m,m))),np.ones((1,k)))
    base = f.cumsum()
    prices = np.tile(c,m)
    bounds = [(0.,a) for a in x.ravel()]
    lower = lp(prices,-gain,base,bounds)
    oracle = np.array([d-lp(-row,np.vstack((-gain,prices)),np.r_[base,budget],bounds)
                       for d,row in zip(base,gain)])
    ratio = -lp(np.r_[np.zeros(x.size),-1.],
                np.r_[np.column_stack((-gain,oracle)), np.r_[prices,0.][None,:]],
                np.r_[base,budget],bounds+[(0.,1.)])
    return lower,oracle,ratio


class SignedSurplusTest(unittest.TestCase):
    def test_against_lp(self):
        rng = np.random.default_rng(331)
        for _ in range(120):
            m,k = rng.integers(1,9,size=2)
            x = np.maximum(rng.uniform(-.4,1.,(m,k)),0.)
            c = np.sort(rng.uniform(.01,1.,k))
            f = rng.uniform(-1.,.25,m)*x.sum(1)
            budget = (x*c).sum()*rng.uniform(.2,1.)
            min_cost = optimize(f,x,c,(x*c).sum(),True).cost
            budget = max(budget,min_cost)
            plan = optimize(f,x,c,budget)
            floor_cost,oracle,ratio = reference(f,x,c,budget)
            self.assertAlmostEqual(floor_cost,plan.floor_cost,places=7)
            np.testing.assert_allclose(plan.targets,oracle,atol=1.e-7)
            self.assertAlmostEqual(ratio,plan.ratio,places=6)
            self.assertTrue((np.cumsum(f+plan.acquired.sum(1))>=oracle*ratio-1.e-7).all())
            self.assertLessEqual(plan.cost,budget+1.e-8)
        with self.assertRaises(ValueError):
            optimize([-1],[[.5]],[1.],1.)
        with self.assertRaises(ValueError):
            optimize([-1],[[1.]],[1.],.25)

    def test_signed_problem_and_weighted_rate_guarantee(self):
        rng = np.random.default_rng(4157)
        for trial in range(18):
            p = rng.exponential(size=(37,101))
            p[:,67:] *= rng.choice([0.,1.],size=(37,1))
            p[:4] = p[5]
            f = UniformBins(p)
            r = rng.uniform(.4,8.,f.n)
            r[:4] = (3.94,3.95,6.95,7.)
            w = rng.exponential(size=f.n)
            t = 7.
            c = calibration(f,r,t,n=9)
            teacher = c.solve(w)[0]
            z = bands(f,r,t,teacher,n=9)
            np.testing.assert_allclose(z.template,apply(f,r,t,teacher),atol=1.e-10)
            np.testing.assert_allclose(z.cost(z.template),c.expense(z.template-r),atol=1.e-12)
            for kappa in (1.,2.,4.,8.,16.):
                for upward in (False,True):
                    d = z.pieces(kappa,upward)
                    model,plan = d.solve(w)
                    a = d.issue(model)
                    self.assertGreaterEqual(np.min(a-floor(r,t)), -1.e-9)
                    if upward:
                        self.assertTrue((a>=r-1.e-9).all())
                    for bound in (3.95,t-.05,t):
                        self.assertTrue(np.array_equal(a>=bound,r>=bound))
                    change = np.average(z.cost(a)-z.cost(z.template),weights=w)
                    self.assertAlmostEqual(change,plan.cost-plan.budget,places=8)
                    self.assertLessEqual(change,1.e-8)
                    q,base,sizes = aggregate(z.score,d.start,d.sizes,w)
                    frac = model.fraction(q)
                    np.testing.assert_allclose(frac*sizes,plan.acquired,atol=2.e-9)
                    income = base+np.sum(frac*sizes,axis=1)
                    self.assertTrue((income.cumsum()>=plan.ratio*plan.targets-1.e-8).all())
                    realized = kink(a-z.template,kappa)
                    for exp in (0., .2, .5, 1., 2.):
                        monotone = z.score**exp/kappa
                        rates = monotone*rng.uniform(1.,kappa,f.n)
                        lower = np.average(monotone*realized,weights=w)
                        actual = np.average(rates*(a-z.template),weights=w)
                        self.assertGreaterEqual(lower,-1.e-8)
                        self.assertGreaterEqual(actual,lower-1.e-8)

    def test_risk_majorant(self):
        rng = np.random.default_rng(3582)
        f = UniformBins(rng.exponential(size=(70,101)))
        r = rng.uniform(-.4,7.,f.n)
        w = rng.exponential(size=f.n)
        t = 6.
        for rho in (1.,1.01,1/.88,2.):
            teacher = calibration(f,r,t,rho=rho).solve(w)[0]
            z = bands(f,r,t,teacher,rho=rho)
            for _ in range(12):
                # A step distribution concentrated at each bin's centre is
                # not uniform inside the bin. Use exact uniform-bin integrals.
                reweight = rng.uniform(1.,rho,size=f.p.shape)
                h = UniformBins(f.p*reweight)
                self.assertTrue(np.all((h.p<=rho*f.p+1.e-13)&(h.p>=f.p/rho-1.e-13)))
                for a in [z.minimum,z.template,rng.uniform(z.minimum,z.upper)]:
                    true = 2*(h.integral(a)-h.integral(r))-(a-r)
                    self.assertTrue((true<=z.cost(a)+1.e-10).all())

    def test_degenerate(self):
        z = optimize([0.,0.],np.zeros((2,2)),[.5,1.],0.)
        self.assertEqual(z.ratio,1.)
        self.assertEqual(z.cost,0.)
        with self.assertRaises(ValueError):
            aggregate([1.,2.],[-.1,0.],np.zeros((2,2)),[1.,1.])
