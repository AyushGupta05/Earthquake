import unittest

import numpy as np

from experiments.exchange_risk import table
from experiments.pairing_guard import contrast, exact_radius, matrix_stats, orbit, soft, threshold
from experiments.pairing_limits import (X,Z, enumerate_counts, examples, lower, probability,
                                        reversal, rules, signs, study)


class TestPairingGuard(unittest.TestCase):
    def test_minimal_radius(self):
        # Uniform distance to two equally likely opposite gains.
        self.assertAlmostEqual(exact_radius([1.,-1.],[.5,.5],2),1.-1./np.sqrt(2.))
        vals,t,bound = orbit(np.diag([2.,2.]))
        np.testing.assert_array_equal(vals,[2.,0.])
        self.assertAlmostEqual(t,1.-1./np.sqrt(2.))
        self.assertGreaterEqual(bound,t)
        self.assertEqual(soft(2.,1.,3.),1.)
        self.assertEqual(soft(-3.,2.,1.),-2.)
        self.assertEqual(soft(8.,2.,1.),7.)

    def test_exact_orbits(self):
        rows = list(examples())
        self.assertEqual(len(rows),90)
        self.assertTrue(all(r["conservative"]<=r["budget"]+1.e-12 for r in rows))
        self.assertTrue(all(r["exact"]<=r["threshold"]+1.e-12 for r in rows))

    def test_sorted_algorithm(self):
        rng = np.random.default_rng(1448)
        for n in (2,5,19,100):
            for _ in range(4):
                p,r,q = rng.uniform(-1.,8.,size=(3,n))
                d = rng.uniform(.04,1.25,n)
                w = rng.uniform(.05,10.,n)
                y = np.around(rng.normal(p,d),1)
                u = (y-p)/d
                v = p[:,None]+d[:,None]*u[None,:]
                for t in (-np.inf,3.,6.,y[0],30.):
                    g = w[:,None]*(abs(r[:,None]-v)-abs(q[:,None]-v))
                    g *= u[None,:]>=((t-p)/d)[:,None]
                    out = contrast(y,p,d,r,q,t,w)
                    a,b,var,proxy,m = matrix_stats(g)
                    np.testing.assert_allclose([out["observed"],out["product"],out["variance"]],
                                               [a,b,var],rtol=1.e-10,atol=1.e-10)
                    self.assertGreaterEqual(out["proxy"]+1.e-9,proxy)
                    self.assertGreaterEqual(out["bound"]+1.e-9,m)
                    self.assertLessEqual(abs(out["soft"]-a),out["radius"]+1.e-10)
                    if n<=5:
                        vals,exact,_ = orbit(g)
                        self.assertGreaterEqual(out["radius"]+1.e-10,exact)
                        mse = np.mean((soft(vals,b,out["radius"])-b)**2)
                        self.assertLessEqual(mse,var/n+1.e-10)

    def test_sparse_law_against_general_algorithm(self):
        n = 11
        counts = np.random.default_rng(2148).multinomial(n,probability(.3,.1),size=25)
        result,c,_ = rules(counts,n,.3,.1)
        for i,cnt in enumerate(counts):
            x,z = np.repeat(X,cnt),np.repeat(Z,cnt)
            p = np.full(n,7.)
            y = p+np.where(z==0.,-2.,z)
            b = table(y,np.ones(n),np.arange(n),p,np.ones(n),p,(p+x)[:,None],[6.])
            np.testing.assert_allclose([b.raw[1,0],b.at(1.,1.)[1,0],b.covariance[1,0]],
                [result["observed"][i],result["product"][i],c[i]],atol=1.e-11,rtol=0.)

    def test_distribution(self):
        for rho in (0.,.3,1.):
            state,p = enumerate_counts(6,probability(.5,rho))
            self.assertAlmostEqual(p.sum(),1.)
            self.assertTrue((state.sum(1)==6).all())
            obs = list(study(6,2,1,rho,True))
            self.assertEqual(len(obs),7)
            self.assertAlmostEqual(obs[0]["relative_risk"],1.-.5*rho**2)
            self.assertAlmostEqual(obs[1]["absolute_risk"],
                .5/36.+(.5*rho)**2*(1.-2./6+10./216))
            if rho==0.:
                self.assertAlmostEqual(obs[1]["relative_risk"],1./6.)
                self.assertAlmostEqual(obs[3]["relative_risk"],1./6.)
        self.assertGreater(lower(8192,.125,np.sqrt(4.*np.log(8192)/8192.)),0.)

    def test_no_high_data(self):
        z = list(signs())
        self.assertGreater(z[-1]["no_observed"],.999)
        self.assertLess(z[-1]["no_crossed"],1.e-10)
        self.assertGreater(z[-1]["sign_error_lower"],.49)
        a = reversal(.01,0.)
        b = reversal(.01,1.)
        self.assertGreater(a[-1],0.)
        self.assertLess(b[-1],0.)
        self.assertEqual(a[1],b[1])
        self.assertAlmostEqual(a[1],.01/8.)

    def test_reject_invalid(self):
        with self.assertRaises(ValueError):
            threshold(1,0.,0.,0.)
        with self.assertRaises(ValueError):
            matrix_stats([[2.,3.]])
        with self.assertRaises(ValueError):
            contrast([0.,1.],[1.,0.],[0.,1.],[2.,2.],[1.,1.])
        with self.assertRaises(ValueError):
            exact_radius([1.,2.],[.3,.3],2)
        with self.assertRaises(ValueError):
            orbit(np.zeros((9,9)))
