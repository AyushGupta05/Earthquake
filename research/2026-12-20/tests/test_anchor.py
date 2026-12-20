import unittest

import numpy as np

from experiments.agreement import envelope
from experiments.anchored import Anchored
from experiments.consensus import combine
from experiments.dominance import Dominance
from experiments.pricing import price, choose
from experiments.projection import UniformBins
from experiments.signs import calibrated, fit_sign, group_partition, remap_level


class AnchorTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(32)
        self.cdf = UniformBins(self.rng.random((25,12)),lower=-.5,width=.5)
        self.r = self.rng.uniform(.5,4.,25)
        self.below = self.rng.uniform(.15,.85,25)

    def test_exact_conditional_excess(self):
        rho = 1/.88
        t, r = 3.7, 2.4
        f = UniformBins([[1., 2., 4., 4., 7.]],lower=0.,width=1.)
        rule = Anchored(f,r,t,.32,rho)
        z = (np.arange(100000)+.5)/20000
        w = np.repeat(f.p[0],20000)/20000
        w[z<r] *= .32/w[z<r].sum()
        w[z>=r] *= .68/w[z>=r].sum()
        w[z>=r] *= np.where(z[z>=r]<rule.switch[0], rho, 1/rho)
        for a in [r,2.8,t,4.8,2*t-r]:
            c,h = rule.costs(a)
            change = abs(a-z)-abs(r-z)
            self.assertAlmostEqual(c[0],np.sum(w*change),delta=1.e-5)
            self.assertAlmostEqual(h[0],np.sum(w*change*(z>=t)),delta=1.e-5)
        with self.assertRaises(ValueError):
            rule.cdf(r-.01)

    def test_neutral_calibration_and_upper_median(self):
        f,r = self.cdf,self.r
        p = f.prob(r)
        plain = Dominance(f,r,3.2,1.)
        a = Anchored(f,r,3.2,p,1.)
        b = Anchored(f,r,3.2,self.below,1.)
        for k in [0.,.4,42.,1000.]:
            np.testing.assert_allclose(choose(plain,k),choose(a,k),atol=1.e-10)
            np.testing.assert_allclose(calibrated(f,r,3.2,self.below,k,rho=1.),choose(b,k),atol=1.e-10)
        np.testing.assert_allclose(remap_level(.5,p,p),.5)
        np.testing.assert_allclose(b.cdf(r),self.below)
        with self.assertRaises(ValueError):
            Anchored(f,r,3.,1.,1.)

    def test_minimum_and_spending(self):
        a = Anchored(self.cdf,self.r,3.2,self.below,1.3)
        for k in [0.,.5,9.]:
            x = a.action(k)
            def cost(z):
                c,h = a.costs(z)
                return c+k*h
            v = cost(x)
            for s in np.linspace(0,1,81):
                z = np.minimum(a.r+s*(a.cap-a.r),a.cap)
                self.assertTrue((cost(z)>=v-1.e-10).all())
        k,m,u = price(a,np.ones(len(self.r)),.25)
        self.assertGreaterEqual(k,0.)
        self.assertLessEqual(u,.75*m+1.e-10)
        w = combine(self.r,choose(a,0.),choose(a,3.),choose(a,1.),3.2)
        np.testing.assert_allclose(w,choose(a,1.))

    def test_in_sample_sign_fit_and_groups(self):
        groups = np.arange(200)//2
        blocks = group_partition(groups%5,groups)
        self.assertTrue(np.all(blocks[1::2]==blocks[::2]))
        x = np.linspace(-2,2,200)
        q = np.full(200,.5)
        fit = fit_sign(x[:,None],q,x>0,np.ones(200))
        self.assertGreater(fit.prob(x[:,None],q)[-1],.85)
        with self.assertRaises(ValueError):
            fit_sign(x[:,None],q,x,np.ones(200))

    def test_single_view_reduces_to_ordinary_robust_rule(self):
        for rho in (1.,1.1):
            for k in (0.,1.,3.):
                rule = Dominance(self.cdf,self.r,3.2,rho)
                x = envelope([self.cdf],self.r,3.2,k,rho)
                np.testing.assert_allclose(choose(rule,k),x)
        with self.assertRaises(ValueError):
            combine(self.r, self.r-.1, self.r, self.r,3.2)


if __name__=="__main__":
    unittest.main()
class OptionalCalibrationTests(unittest.TestCase):
    def test_omits_cross_validation_instead_of_splitting_an_earthquake_sequence(self):
        from contextlib import redirect_stdout
        import io
        from experiments.sign_audit import optional_partition
        g=np.arange(80)
        f=g%5
        np.testing.assert_array_equal(optional_partition(f,g),group_partition(f,g))
        g[f==2]=2
        with redirect_stdout(io.StringIO()):
            self.assertIsNone(optional_partition(f,g))
        with self.assertRaises(ValueError):
            group_partition(f,g)
