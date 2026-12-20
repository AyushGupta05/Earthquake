import unittest

import numpy as np
from scipy.optimize import linprog, minimize_scalar

from experiments.conditional import Conditional
from experiments.projection import UniformBins


class FractionalTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(171)
        self.f = UniformBins(rng.uniform(.1,1.,(50,101)))
        self.r = rng.uniform(1.,8.,50)
        self.t = 5.
        self.rho = 1.42
        self.m = Conditional(self.f,self.r,self.t,self.rho)

    def test_adversary_on_coarse_bins_vs_independent_lp(self):
        # Approximate a uniform histogram by many quadrature points, solving
        # over their density weights with a general-purpose LP for each row.
        rng = np.random.default_rng(7)
        f = UniformBins(rng.uniform(.1,1.,(7,8)),lower=3,width=.5)
        r = np.array([3.1,4.1,4.3,4.6,4.8,5.,5.7])
        m = Conditional(f,r,5.,1.6)
        y = 3.+(np.arange(8*200)+.5)*.5/200
        for g in [0.,.04,.15,.4,1.3]:
            a = (r+.75*(m.cap-r)).clip(r,m.cap)
            exact, _ = m.benefit(a,g)
            for i in range(len(r)):
                p = np.repeat(f.p[i]/200,200)
                utility = (abs(r[i]-y)-abs(a[i]-y)-g)*(y>=5.)
                lp = linprog(utility,A_eq=np.ones((1,len(p))),b_eq=np.ones(1),
                             bounds=np.column_stack([p/1.6,p*1.6]))
                self.assertTrue(lp.success)
                self.assertAlmostEqual(exact[i],lp.fun,delta=1.e-6)

    def test_priced_points_optimal(self):
        m = self.m
        for k in [0.,.02,.5,1.,5.,50.,1000.]:
            for g in [0.,.03,.2,.8,3.]:
                a = m.act(g,k)
                value = m.cost(a)-k*m.benefit(a,g)[0]
                for v in [m.r,m.cap,(m.r+g).clip(m.r,m.cap),
                          m.t.clip(m.r,m.cap),*[(m.r+u*(m.cap-m.r)).clip(m.r,m.cap)
                                               for u in [.13,.34,.55,.75,.9]]]:
                    self.assertTrue(np.all(value<=m.cost(v)-k*m.benefit(v,g)[0]+2.e-7))
                if g==0.:
                    # Only here can the worst numerator and ordinary MAE
                    # both use the low-valued distribution with no move-dependence.
                    from experiments.pricing import choose
                    np.testing.assert_allclose(a,choose(m.base,k),atol=1.e-7,rtol=0.)

    def test_independent_optimum_per_row(self):
        for i in (0,5,7,12,16):
            m = Conditional(UniformBins(self.f.p[i:i+1]),self.r[i:i+1],self.t,self.rho)
            for g,k in ((.43,1),(.15,2),(.04,16)):
                def value(v):
                    return float((m.cost(v)-k*m.benefit(v,g)[0])[0])
                z = minimize_scalar(value,method="bounded",bounds=(m.r[0],m.cap[0]))
                self.assertLessEqual(value(m.act(g,k)),z.fun+1.e-8)

    def test_fractional_score_and_optimum(self):
        rng = np.random.default_rng(53)
        # A reference substantially below the median gives a strict cost budget.
        pmf = rng.uniform(.1,1.,size=(54,101))
        pmf[:,60:] *= 4.
        f = UniformBins(pmf)
        ref = rng.uniform(3.1,6.,size=54)
        m = Conditional(f,ref,6.,1.35)
        w = rng.uniform(size=54)
        fit = m.fit(w)
        a = m.act(fit.gain,fit.price)
        saving = m.guaranteed(a,w)
        self.assertLessEqual(fit.lower,saving+1.e-8)
        self.assertGreaterEqual(fit.upper,saving-1.e-8)
        self.assertLess(fit.upper-fit.lower,1.e-5)
        self.assertTrue(fit.converged)
        from experiments.pricing import price,choose
        k,_,_ = price(m.base,w,.25)
        self.assertLessEqual(m.guaranteed(choose(m.base,k),w),saving+5.e-6)


if __name__=="__main__":
    unittest.main()
