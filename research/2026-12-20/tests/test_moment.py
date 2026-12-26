import unittest
import numpy as np
from scipy.optimize import linprog

from experiments.moment import allocate,empirical,envelope


class MomentTests(unittest.TestCase):
    def test_envelope_is_sharp_simultaneously(self):
        rng = np.random.default_rng(397)
        k = np.array([0.,.02,.1,.28,.44,.8,1.])
        for _ in range(15):
            b,q = k*rng.random(len(k)),rng.uniform()
            h = envelope(k,b,q)
            self.assertTrue((h+1.e-12>=b).all())
            slopes = np.diff(h)/np.diff(k)
            # Discrete least favourable distribution on knots.
            prob = -np.diff(np.r_[1.,slopes,0.])
            self.assertGreaterEqual(prob.min(),-1.e-10)
            self.assertGreaterEqual(prob[-1]+1.e-10,q)
            np.testing.assert_allclose(np.minimum.outer(k,k)@prob,h)
            z = np.unique(np.r_[k,np.linspace(0,1,64)])
            for s in rng.uniform(size=4):
                res = linprog(np.minimum(s,z),-np.minimum.outer(k,z),-b,
                              A_eq=np.ones((1,len(z))),b_eq=[1.],
                              bounds=[(0.,1.)]*(len(z)-1)+[(q,1.)],method="highs")
                self.assertTrue(res.success)
                self.assertAlmostEqual(res.fun,np.interp(s,k,h),places=8)

    def test_allocation_against_independent_lp(self):
        rng = np.random.default_rng(5875)
        x = np.array([0.,.1,.25,.5,.75,.875,1.])
        for spend in [0.,.25,.9,1.]:
            for j in range(23):
                n = 18
                b,q,w = rng.random((n,len(x)))*x,rng.uniform(0,.4,n),rng.uniform(size=n)
                q[::4] = 0.
                w[::7] = 0.
                w /= w.sum()
                opt = allocate(x,b,q,w,spend)
                # Randomize arbitrarily among knots within each group.
                gain = 2*opt.low_curve-x
                c = -np.outer(q*w,x).ravel()
                a = -(w[:,None]*gain).reshape(1,-1)
                eq = np.kron(np.eye(n),np.ones((1,len(x))))
                res = linprog(c,a,[-(1-spend)*opt.best_mean],A_eq=eq,b_eq=np.ones(n),method="highs")
                self.assertTrue(res.success)
                self.assertAlmostEqual(opt.tail_gain,-res.fun,places=7)
                self.assertGreaterEqual(opt.mean_gain+1.e-10,opt.best_mean*(1-spend))

    def test_empirical_l1_identity(self):
        rng = np.random.default_rng(417)
        x = np.linspace(0,1,31)
        r = rng.uniform(-1,2,501)
        d = rng.uniform(0,.5,501)
        d[::8] = 0.
        y,w = rng.normal(1.5,1.7,501),rng.uniform(.2,10,501)
        z = rng.integers(0,5,len(d))
        m,h,p = empirical(x,y,r,d,z,w,7,3.)
        for spend in [0.,.2,1.]:
            sol = allocate(x,h,p,m,spend)
            actual = np.abs(r-y)-np.abs(r+sol.step[z]*d-y)
            self.assertGreaterEqual(np.average(actual,weights=w)+1.e-10,sol.mean_gain)
            self.assertAlmostEqual(np.average(actual*(y>=3.),weights=w),sol.tail_gain)
        with self.assertRaises(ValueError):
            empirical(x,y,r,d,z,w,7,1.)
        with self.assertRaises(ValueError):
            envelope([0.,.1,1.],[0.,.4,.7],.1)
