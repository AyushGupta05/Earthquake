"""Separate LP with auxiliary absolute values and exhaustive profiles for P14."""
import itertools
import unittest

import numpy as np
from scipy.optimize import linprog

from experiments.exposure_policy import Problem,features,support,worst_mean


def all_profiles(n):
    parts=[[1.,i/j] for i,j in zip(n[:-1],n[1:])]
    return np.array([np.cumprod([1.,*p]) for p in itertools.product(*parts)])


def oracle(r,d,y,size,g,b,t,w,n_groups,kind,margin):
    use,inv=np.unique(size,return_inverse=True)
    p=all_profiles(use)
    if kind=="endpoints":
        p=p[[0,-1]]
    if kind=="row":
        p=p[:1]
    # Variables are multipliers, worst fraction, absolute losses.
    n=len(r)
    ident=np.eye(n_groups+1+n)
    pred=d[:,None]*ident[g]
    absolute=ident[-n:]
    alpha=ident[n_groups]
    obj=.95*alpha+.05*(w@pred)/(w@d)
    a=[*(pred-absolute),*(-pred-absolute)]
    rhs=[*(y-r),*(r-y)]
    claims=[b>=q for q in np.unique(b)]
    claims.extend(y>=q for q in np.unique(y[y>=t]))
    for v in p:
        h=w*v[inv]
        a.append(h@(absolute+margin*pred))
        rhs.append(h@np.abs(r-y))
        for mask in claims:
            a.append((h[mask]@d[mask])*alpha-h[mask]@pred[mask])
            rhs.append(0.)
    out=linprog(-obj,A_ub=a,b_ub=rhs,bounds=[(0.,1.)]*(n_groups+1)+[(0.,None)]*n,
                method="highs",options=dict(primal_feasibility_tolerance=1.e-10,
                                           dual_feasibility_tolerance=1.e-10))
    if not out.success:
        raise ArithmeticError(out.message)
    return -out.fun


class ExposurePolicyTest(unittest.TestCase):
    def test_support_ratio(self):
        rng=np.random.default_rng(395)
        for rep in range(45):
            n=np.cumsum(rng.integers(1,11,size=rep%9+1))
            a=rng.normal(size=(7,len(n)))
            b=rng.uniform(.02,2.,size=len(n))
            p=all_profiles(n)
            v,w=support(n,a)
            totals=np.einsum("ij,kj->ik",a,p)
            self.assertTrue(np.isfinite(totals).all())
            np.testing.assert_allclose(v,totals.max(axis=1),atol=1.e-12)
            np.testing.assert_allclose(v,(w*a).sum(1),atol=1.e-12)
            ratio,w=worst_mean(n,a[0],b)
            self.assertAlmostEqual(ratio,np.max(totals[0]/(p*b).sum(axis=1)),places=11)
            self.assertAlmostEqual(ratio,(w@a[0])/(w@b),places=11)

    def test_two_endpoints_insufficient(self):
        n=np.array([1.,2.,4.])
        a=np.array([-2.,5.,-3.])
        self.assertLessEqual(support(n,a,"endpoints")[0],0.)
        val,w=support(n,a)
        self.assertAlmostEqual(val,1.5)
        np.testing.assert_array_equal(w,[1.,1.,.5])

    def test_independent_lp(self):
        rng=np.random.default_rng(6102)
        for rep in range(72):
            n=rng.integers(5,16)
            r=rng.uniform(-.2,1.2,size=n)
            size=rng.choice([1,3,5,10,12],n)
            d=rng.uniform(.01,.7,size=n)
            if rep%2:
                d[0]=0.
            y=r+rng.normal(.05,.43,size=n)
            if rep%5:
                y[-1]=2.2
            if rep%3:
                y[2]=r[2]
            w=rng.uniform(.5,1.5,size=n)
            g=rng.integers(0,5,size=n)
            b=rng.integers(0,4,size=n)
            kind=("row","endpoints","all","all")[rep%4]
            margin=(.02,.0,.1)[rep%3]
            sol=Problem(r,d,y,size,g,b,2.,w,5).solve(kind,margin=margin)
            val=oracle(r,d,y,size,g,b,2.,w,5,kind,margin)
            self.assertAlmostEqual(sol.objective,val,places=6)
            self.assertLessEqual(sol.residual,2.1e-8)
            self.assertLessEqual(abs(sol.objective-sol.upper),5.e-8)
            a=sol.predict(r,d,g)
            self.assertTrue((a>=r).all())
            self.assertTrue((a<=r+d+1.e-9).all())

    def test_boundary(self):
        g,b=features(np.array([.1,.42,.50]),np.array([0.,1.e-3,.2]))
        np.testing.assert_array_equal(g,[0,24,48])
        np.testing.assert_array_equal(b,[0,3,6])
        r=np.ones(3)
        y=np.array([1.,1.,1.])
        size=np.array([1,2,2])
        q=Problem(r,np.zeros(3),y,size,g,b,3.)
        self.assertEqual(q.solve().retention,1.)
        q=Problem(r,r,y,size,g,b,3.)
        self.assertEqual(q.solve().objective,0.)
        self.assertEqual(q.solve(common=True).mean_retention,0.)
        q=Problem(r,r,y+.25,size,g,b,3.)
        self.assertAlmostEqual(q.solve(common=True).mean_retention,.5/1.02,places=12)
        with self.assertRaises(ValueError):
            Problem(r,r,y,size,g,b,1.5)
        with self.assertRaises(ValueError):
            support([2,1],[1,2])


if __name__=="__main__":
    unittest.main()
