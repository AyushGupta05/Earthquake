import unittest
import numpy as np
from scipy.sparse import csr_matrix

from experiments.connectivity import variance,fit,policy
from experiments.connectivity_audit import ordinary


class ConnectivityTests(unittest.TestCase):
    def test_precision(self):
        rng = np.random.default_rng(197)
        for size in ((2,9),(1,1),(15,4),(4,4),(6,570)):
            x = rng.lognormal(size=size)
            lap = np.diag(x.sum(0))-np.einsum("ij,ik->jk",x,x/x.sum(1)[:,None])
            last = None
            for p in (.5,1.,2.):
                actual,bound = variance(csr_matrix(x),p)
                truth = np.linalg.inv(np.eye(size[1])+lap/p).diagonal()
                np.testing.assert_allclose(actual,truth,rtol=1.e-11)
                self.assertTrue((bound<=actual+1.e-10).all())
                if last is not None:
                    self.assertTrue((actual>=last-1.e-10).all())
                last = actual

    def test_sites(self):
        w = np.ones(5)
        ev = np.array([0,0,0,1,2])
        site = np.array(["aa","aa","bb","bb","cc"])
        result = fit(ev,site,ev<1,w)
        np.testing.assert_allclose(result.at(["cc","bb","aa","dd"]),[0.,2./7,2./7,0.])
        self.assertAlmostEqual(result.c,4./5*2./7)
        self.assertAlmostEqual(result.c,fit(ev,site,ev<1,w*32).c)
        self.assertAlmostEqual(fit(ev,site,ev==1,w).c,0.)
        self.assertAlmostEqual(fit(ev,site,ev==-1,w).c,0.)
        with self.assertRaises(ValueError):
            fit(ev,site,ev<1,-w)

    def test_forecast(self):
        w = np.ones(2)
        support = {v:fit([0,0],["a","b"],w>0,w,v) for v in (.5,1.,2.)}
        c = support[1.].c
        z = policy(w,w+1,.01,w*.5,["a","b"],support,w,1.1)
        np.testing.assert_allclose(z["P66"],w+c**2+.5*c)
        np.testing.assert_allclose(z["P66"],z["P66_local"])
        self.assertTrue((z["P66_alarm"]<1.1).all())
        self.assertTrue((z["P66"]>1.1).all())

    def test_ordinary(self):
        rng = np.random.default_rng(9922)
        p,r = rng.random((600,101)),rng.normal(4.,1.,600)
        a = p,r,5.,rng.uniform(2.,6.,600),np.ones(600),np.arange(600)//4
        q,s = ordinary(*a,None)
        fixed,t = ordinary(*a,s)
        self.assertEqual(s,t)
        np.testing.assert_array_equal(q(p,r),fixed(p,r))
        zero,_ = ordinary(*a,0.)
        np.testing.assert_array_equal(zero(p,r),r)
