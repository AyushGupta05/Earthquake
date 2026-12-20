import unittest

import numpy as np
from scipy.optimize import linprog

from experiments.quantile_budget import compress,fit,solve


def lp(f,x,c,budget,fraction):
    """Independent LPs over individual marginal movements and the ratio."""
    n,k=x.shape
    rows=np.repeat(np.eye(n),k,axis=1)
    costs=np.tile(c,n)
    bounds=[(0.,s) for s in x.ravel()]
    prefix=rows.cumsum(0)
    def oracle(objective):
        answer=linprog(-objective,A_ub=costs[None,:],b_ub=[budget],bounds=bounds,method="highs")
        assert answer.success
        return -answer.fun
    singles=np.array([oracle(row) for row in rows])+f
    prefixes=np.array([oracle(row) for row in prefix])+f.cumsum()
    def find(r,cum,targets,extra=False):
        a=np.vstack((np.r_[costs,0.],np.column_stack((-r,targets))))
        b=np.r_[budget,cum]
        if extra:
            a=np.vstack((a,np.column_stack((-rows,np.zeros(n)))))
            b=np.r_[b,f-fraction*robust*singles]
        result=linprog(np.r_[np.zeros(n*k),-1.],A_ub=a,b_ub=b,bounds=bounds+[(0.,1.)],
                       method="highs")
        assert result.success
        return -result.fun
    robust=find(rows,f,singles)
    return singles,prefixes,robust,find(prefix,f.cumsum(),prefixes,True)


class QuantileOptimization(unittest.TestCase):
    def test_weighted_random_against_linear_program(self):
        rng=np.random.default_rng(62771)
        for j in range(78):
            n,k=int(rng.integers(1,9)),int(rng.integers(1,8))
            x=rng.random((n,k))
            x[rng.random((n,k))<.45]=0
            f=rng.uniform(0,.6,n) if j%3 else np.zeros(n)
            c=np.sort(rng.uniform(.03,1.,k))
            b=rng.uniform(0,.95)*np.sum(x*c) if j%9 else 0.
            frac=(0.,.5,1.)[j%3]
            a=solve(f,x,c,b,reserve=frac)
            single,targets,rho,level=lp(f,x,c,b,frac)
            np.testing.assert_allclose(single,a.singleton,atol=1.e-9)
            np.testing.assert_allclose(targets,a.targets,atol=1.e-9)
            self.assertAlmostEqual(rho,a.max_robust,6)
            self.assertAlmostEqual(level,a.level,6)
            self.assertGreaterEqual(a.robust+1.e-9,frac*rho)
            if not frac:
                score=np.linspace(1,0,n)
                model=compress(score,x,a)
                np.testing.assert_allclose(model.fraction(score)*x,a.acquired,atol=1.e-9)

    def test_ties_and_arbitrary_score_transform(self):
        rng=np.random.default_rng(12987)
        for _ in range(40):
            n=100
            score=rng.integers(0,15,n)/15.
            f=rng.random(n)*.01
            x=rng.integers(0,3,(n,13))*.02
            w=rng.uniform(.01,3.,n)
            c=np.linspace(.005,1,13)
            u,plan=fit(score,f,x,c,w,.05)
            other,p=fit(score**4,f,x,c,w,.05)
            q=np.linspace(0.,1.,101)
            np.testing.assert_array_equal(u.fraction(q),other.fraction(q**4))
            self.assertTrue((np.diff(u.fraction(q),axis=0)>=0.).all())
            self.assertTrue((np.diff(u.fraction(q),axis=1)<=1.e-10).all())
            self.assertAlmostEqual(p.level,plan.level)
            self.assertLessEqual(float(np.sum(w[:,None]*u.fraction(score)*x*c)),.05+1.e-9)

    def test_expensive_capacity_only_then_affordable_capacity(self):
        free=np.zeros(2)
        x=np.array([[0.,1.],[2.,0.]])
        c=np.array([.5,1.])
        p=solve(free,x,c,1.)
        self.assertAlmostEqual(p.level,2./3.,8)
        np.testing.assert_allclose(p.acquired,[[0.,2./3.],[2./3.,0.]],atol=1.e-9)
        self.assertAlmostEqual(p.max_robust,.5,8)
        q=solve(free,x,c,1.,reserve=1.)
        self.assertAlmostEqual(q.level,.5,8)

    def test_zero_and_invalid_input(self):
        for x in (np.zeros((3,4)),np.ones((3,4))):
            a=solve(np.zeros(3),x,[.1,.2,.3,1.],0.)
            self.assertEqual(a.level,1.)
            self.assertEqual(np.sum(a.acquired),0.)
        with self.assertRaises(ValueError):
            solve([0.],[[1.,1.]],[.2,.1],0.)
        with self.assertRaises(ValueError):
            solve([0.],[[1.,1.]],[.1,.2],-.1)
        with self.assertRaises(ValueError):
            fit([.5],[1.],[[1.]],[.2],[-1.],0.)
class RuleTests(unittest.TestCase):
    def test_rule_has_only_a_single_incomplete_class_and_exact_cost_certificate(self):
        from experiments.projection import UniformBins
        from experiments.quantile_rule import apply,calibration,calibrated_rule,calibrated_fraction
        from experiments.dominance import Dominance
        rng=np.random.default_rng(84323)
        for rep in range(12):
            n=121
            mass=rng.random((n,101))**4
            mass[rng.random(mass.shape)<.63]=0.
            f=UniformBins(mass)
            ref=f.quantile(.5)+rng.uniform(-1.7,1.7,n)
            ref[0]=3.95
            ref[1]=5.95
            w=rng.uniform(.1,1.,n)
            w/=w.sum()
            ev=calibration(f,ref,6.)
            for which in ("rank","uniform","prob","reverse","zero"):
                if which in ("rank","reverse"):
                    u,plan,b=ev.solve(w,reverse=which=="reverse")
                    v=apply(f,ref,6.,u,reverse=which=="reverse")
                    s=1.-ev.score if which=="reverse" else ev.score
                    move=u.movement(s,ev.free,ev.sizes)
                    np.testing.assert_allclose(ref+move,v,atol=1.e-10)
                    self.assertLessEqual(plan.cost,b+1.e-10)
                else:
                    frac=0. if which=="zero" else .25
                    rule=calibrated_rule(ev,w,frac,uniform=which=="uniform")
                    p=calibrated_fraction(ev,rule,uniform=which=="uniform")
                    move=ev.free+(p*ev.sizes).sum(1)
                    v=ref+move
                    if not frac:
                        np.testing.assert_array_equal(move,ev.free)
                for t in (3.95,5.95,6.):
                    np.testing.assert_array_equal(v>=t,ref>=t)
                self.assertTrue(np.all(move>=0.))
                actual=Dominance(f,ref,6.,ev.rho).costs(v)[0]
                upper=ev.expense(move)
                self.assertTrue(np.all(actual<=upper+1.e-10))
                self.assertLessEqual(np.sum(w*upper),-.75*np.sum(w*ev.credit)+1.e-10)

    def test_tail_support_and_extreme_distributions(self):
        from experiments.projection import UniformBins
        from experiments.quantile_rule import apply,calibration
        z=np.zeros((4,101))
        z[np.arange(4),[0,1,70,100]]=1.
        f=UniformBins(z)
        r=np.array([1.,1.,5.,2.])
        ev=calibration(f,r,5.)
        model,p,b=ev.solve(np.ones(4))
        v=apply(f,r,5.,model)
        for y in (5.,6.,8.,10.):
            self.assertTrue((abs(y-v)<=abs(y-r)+1.e-10).all())
        np.testing.assert_array_equal(v>=3.95,r>=3.95)
        self.assertLessEqual(p.cost,b+1.e-12)
        self.assertTrue(np.allclose(ev.score,[0,0,1,1]))
class TestCostPaths(unittest.TestCase):
    def test_complete_ties_crossing_and_interpolation(self):
        from experiments.quantile_path import nodes,optimum,Segments
        rng=np.random.default_rng(90812)
        for _ in range(25):
            step=rng.uniform(.1,1.,27)
            e=rng.uniform(-1.,.3,len(step))
            high=e+step<0.
            e[0]=-1.3
            high[0]=True
            score=rng.choice([.10,.25,.50],len(step))
            prices=rng.choice([.10,.25,.50],len(step))
            eff=score/prices
            p=Segments(e,step,high,score,prices,0.,0.,len(e),int(high.sum()))
            x,y=nodes(p)
            a,b=[0.],[0.]
            for threshold in np.unique(eff)[::-1]:
                selected=eff==threshold
                crosses=-e[selected]/step[selected]
                for tie in [*sorted(crosses[(crosses>0)&(crosses<1)]),1.]:
                    new=e+step*np.where(eff==threshold,tie,eff>threshold)
                    d=abs(new)-abs(e)
                    a.append(d.mean())
                    b.append(d[high].mean())
            np.testing.assert_allclose(a,x,rtol=0.,atol=1.e-12)
            np.testing.assert_allclose(b,y,rtol=0.,atol=1.e-12)
        self.assertAlmostEqual(optimum(np.array([1.,-2.,1.]),np.array([1.,0.,-3.]),0.),-2.)
        self.assertTrue(np.isnan(optimum(np.array([2.,3.]),np.array([1.,0.]),1.)))

    def test_transfer_bounds_for_fresh_designs(self):
        from experiments.quantile_shift import profile,discrepancy
        rng=np.random.default_rng(341)
        for i in range(32):
            def panel(n):
                score=rng.choice([.05,.1,.6,.9],n)
                amount=rng.random((n,3))
                free=rng.random(n)
                earned=rng.random(n)
                used=amount*np.greater.outer(score,[0.,.4,.7])
                moved=free+used.sum(1)
                return profile(score,free,amount,np.array([.1,.4,.9]),np.ones(n),earned,{"x":moved})
            mu,x=panel(100)
            nu,y=panel(20)
            bound=discrepancy(mu,nu)
            self.assertLessEqual(abs(x["x"][-1]-y["x"][-1]),bound["max_movement_discrepancy"]+1.e-10)
            self.assertLessEqual(abs(mu.oracle[-1]-nu.oracle[-1]),bound["max_oracle_discrepancy"]+1.e-10)
class FoldEnvelopeTests(unittest.TestCase):
    def test_convex_sum_matches_joint_enumeration(self):
        from itertools import product
        from experiments.price_envelope import chain,convex_sum,reduce_hull
        rng=np.random.default_rng(357)
        for repeat in range(12):
            pieces=[]
            raw=[]
            for size in (2,4,6,3):
                x=rng.normal(size=size)
                y=-np.sort(rng.uniform(size=size))
                pieces.append(chain(x,y))
                raw.append([(0.,0.),*zip(x,y)])
            exact=np.asarray([np.sum(v,axis=0) for v in product(*raw)])
            a,b=reduce_hull(exact[:,0],exact[:,1])
            x,y=convex_sum(pieces)
            np.testing.assert_allclose(x,a,atol=1.e-12)
            np.testing.assert_allclose(y,b,atol=1.e-12)

    def test_chain_elimination_matches_direct_hull(self):
        from experiments.price_envelope import chain,reduce_hull
        rng=np.random.default_rng(182)
        x=np.arange(7500)+rng.uniform(-2.,2.,7500)
        y=-rng.random(7500).cumsum()
        a,b=chain(x,y)
        u,v=reduce_hull(np.r_[0.,x],np.r_[0.,y])
        np.testing.assert_array_equal(a,u)
        np.testing.assert_array_equal(b,v)
