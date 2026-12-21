import unittest

import numpy as np

from experiments.block_checks import (check_conditional, compare, draw, exact_risks,
                                       summaries)
from experiments.block_guard import (GroupEvidence, evidence, exponent, gains,
                                     parts, penalty)


class BlockGuard(unittest.TestCase):
    def test_partitions(self):
        for n in range(2,501):
            for b in [None,2,7,n]:
                blocks = parts(n,b)
                self.assertEqual(sum(a*k for a,k in blocks),n)
                self.assertLessEqual(blocks[0][0]-blocks[-1][0],1)
                self.assertTrue(all(a>=2 for a,k in blocks))

    def test_exhaustive_blocks(self):
        for n in [4,5,6,7]:
            x = np.random.default_rng(79+n).integers(-4,4,size=(n,n)).astype(float)
            for b in (2,3,n):
                a = check_conditional(x,b,penalty(n))
                self.assertLessEqual(a["energy"],a["budget"]+1.e-10)
        for row in exact_risks(5,.125):
            self.assertLessEqual(row["energy"],row["budget"]+1.e-11)

    def test_integration(self):
        rng = np.random.default_rng(851)
        for n in (2,3,11,54,187):
            p,q,r = rng.normal(size=(3,n))
            d = rng.uniform(.04,1.25,n)
            y = rng.normal(p,d)
            w = rng.uniform(0.,3.,size=n)
            u = (y-p)/d
            z = p[:,None]+d[:,None]*u
            for cut in [0.,-np.inf,20.,y[0]]:
                mat = (u>=((cut-p)/d)[:,None])*w[:,None]*(abs(r[:,None]-z)-abs(q[:,None]-z))
                for target in (None,2,n):
                    a = evidence(mat,target)
                    b = gains(y,p,d,r,q,cut,w,target)
                    for prop in ("observed","product","local_product","variance","maximum"):
                        np.testing.assert_allclose(getattr(a,prop),getattr(b,prop),
                                                   atol=2.e-7,rtol=1.e-9)
                    np.testing.assert_allclose(a.choose()[0],b.choose()[0],atol=1.e-9)

    def test_reject_or_accept(self):
        m = 4096
        grid = np.tile([1.,-1.],m//2)
        case = gains(7.+grid,np.full(m,7.),np.ones(m),np.full(m,7.),7.+grid,6.)
        point,reject,t,x = case.choose()
        self.assertTrue(reject)
        self.assertAlmostEqual(point,1.)
        self.assertLess(t,1.)
        const = evidence(np.full((7,7),.1))
        self.assertFalse(const.choose()[1])
        self.assertAlmostEqual(const.choose()[0],.1)

    def test_exponent_matches_integral(self):
        n = 512
        for eta in (1.,penalty(n)):
            for v in (.001,.1,3.):
                for c in (-.5,0.,12.):
                    for m in (0.,.05,3.):
                        u = exponent(n,eta,c,v,m)
                        cost = 2.*np.exp(-u)*(abs(c)+np.sqrt(2.*v*(u+1.))+
                                              m/3.*np.hypot(u+1.,1.))**2
                        self.assertAlmostEqual(cost*n/(v+c*c),eta**2,places=10)

    def test_binary_fast_path(self):
        rng = np.random.default_rng(98)
        for n in (4,11,32,76):
            x,z = draw(rng,5,n,.45,.37)
            for target in (2,None,n):
                obj = summaries(x,z,target)
                for j in range(len(x)):
                    case = evidence(np.outer(x[j],z[j]),target)
                    for k in ("observed","product","local_product","variance","maximum"):
                        self.assertAlmostEqual(getattr(obj,k)[j],getattr(case,k),places=11)
        for rho in (0.,1.):
            rows = list(compare(128,8,0,rho,draws=50))
            self.assertEqual(len(rows),13)
            self.assertEqual(rows[0]["draws"],50)
            self.assertTrue(np.isfinite([r["relative_risk"] for r in rows]).all())

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            parts(1)
        with self.assertRaises(ValueError):
            evidence([[1.,2.]])
        with self.assertRaises(ValueError):
            GroupEvidence(7,1.,1.,0.,-2.,1.).choose()
        with self.assertRaises(ValueError):
            exponent(3,0.,.3,1.,0.)
