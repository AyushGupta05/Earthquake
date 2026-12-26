import itertools
import unittest
import numpy as np
from experiments.coverage_tilt import (kernel, ratios, log_tilt, difference_bound,
                                        tilted, learn, sharp_gap, issue)
from experiments.projection import UniformBins
from experiments.quantile_rule import ceiling


def extreme(n):
    for bits in itertools.product([0,1],repeat=len(n)-1):
        yield np.r_[1.,np.cumprod(np.where(bits, n[:-1]/n[1:],1.))]


class CoverTest(unittest.TestCase):
    def test_all_ratios_and_sharp_gap(self):
        rng = np.random.default_rng(833)
        for _ in range(80):
            k = int(rng.integers(3,13))
            n = np.sort(rng.choice(np.arange(1,101),int(rng.integers(1,8)),replace=False))
            p = rng.exponential(size=(k,len(n)))
            p /= p.sum(1,keepdims=True)
            profiles = np.array(list(extreme(n)))
            bank = np.einsum("en,in->ei",profiles,p)
            expected = np.maximum(1.,(bank[:,:,None]/bank[:,None,:]).max(0))
            r = ratios(n,p)
            np.testing.assert_allclose(np.triu(r,1),np.triu(expected,1),rtol=1.e-10)
            exact = log_tilt(r)
            adjacent = np.r_[np.cumsum(np.log(np.diag(r,1))[::-1])[::-1],0.]
            np.testing.assert_allclose(exact,adjacent,rtol=1.e-9,atol=1.e-10)
            self.assertLessEqual(difference_bound(r,exact), 1.e-10)
            relaxed = log_tilt(r,.03)
            self.assertLessEqual(difference_bound(r,relaxed), .0300000001)
            self.assertTrue((relaxed<=exact+1.e-10).all())
            # Generate an arbitrary base law plus a binary law that attains
            # the largest possible gap to the tight adaptive envelope.
            f = rng.exponential(size=(24,k))
            factor = np.exp(exact[0]-exact[-1])/r[0,-1]
            f[0] = 0.
            f[0,0] = np.sqrt(factor)*np.exp(-exact[0])
            f[0,-1] = 1.
            source = UniformBins(f)
            oracle = np.maximum.reduce([UniformBins(source.p*v).cdf for v in bank])
            cover = tilted(source,exact).cdf
            self.assertLessEqual(np.max(oracle-cover),1.e-11)
            self.assertLessEqual(np.max(oracle-tilted(source,relaxed).cdf),.030000001)
            self.assertAlmostEqual((cover-oracle).max(),sharp_gap(r,exact),places=10)

    def test_sharp_relaxed_binary_case(self):
        n = np.array([1,3,7,10])
        p = np.eye(4)
        r = ratios(n,p)
        self.assertAlmostEqual(r[0,-1],10.)
        q = log_tilt(r,.1)
        self.assertAlmostEqual(difference_bound(r,q),.1)
        law = np.zeros(4)
        law[0] = np.exp(-q[0])*(1-.1)/(1+.1)
        law[-1] = 1.
        f = UniformBins(law[None,:])
        self.assertAlmostEqual((tilted(f,-np.log(n)).cdf-tilted(f,q).cdf).max(),.1)
        self.assertAlmostEqual(sharp_gap(r,log_tilt(r)),0.)
        with self.assertRaises(ValueError):
            sharp_gap(r,q)

    def test_per_record_protection(self):
        rng = np.random.default_rng(722)
        f = UniformBins(rng.exponential(size=(400,101)))
        y = rng.normal(4.,1.,300)
        count = rng.choice([1,2,3,5,19],len(y))
        c = learn(y,count)
        r = rng.uniform(.5,7.,f.n)
        out,bound = issue(f,f,r,6,c)
        for a in out.values():
            self.assertTrue(((r<=a)&(a<=ceiling(r,6))).all())
        a = out["P19"]
        for w in extreme(c.count):
            q = tilted(f,np.log(np.einsum("in,n->i",c.kernel,w)))
            truth = 2*(q.integral(a)-q.integral(r))-(a-r)
            self.assertTrue((truth<=bound+1.e-9).all())
        self.assertTrue((bound<=1.e-10).all())
        with self.assertRaises(ValueError):
            kernel(np.array([4.,5.]),np.array([1,-2]))
        with self.assertRaises(ValueError):
            ratios([2,1],np.eye(2))
