import unittest
import numpy as np

from experiments.menu_checks import active_energy, draw, signed, simulate, vector_risks
from experiments.menu_covariance import estimate
from experiments.menu_gains import Kernel


class SimTest(unittest.TestCase):
    def test_discrete_vector(self):
        g = np.random.default_rng(93).normal(size=(3,2,4))
        v = vector_risks(2,[.25,.5,.25],[.4,.6],g)
        self.assertGreaterEqual(min(v["slack_observed"],v["slack_double"]),-1.e-12)
        self.assertLess(v["bias"],1.e-12)

    def test_active(self):
        m = active_energy(6,64)
        self.assertGreater(m["rejection"],0.)
        self.assertLess(m["energy"],m["budget"])
        with self.assertRaises(ValueError):
            active_energy(6,3)

    def test_signed(self):
        rng = np.random.default_rng(717)
        for n,pi,rho in ((8,.125,.3),(13,1.,0.),(512,1.,.8),(2048,1.,1.)):
            x,z = draw(rng,4,n,pi,rho)
            p = rng.permuted(np.tile(np.arange(n),(len(x),1)),axis=1)
            v,r,s,_ = signed(x,z,np.take_along_axis(z,p,axis=1))
            for j,perm in enumerate(p):
                g = z[j]
                if n<500:
                    ans,m = estimate((x[j,:,None]*g)[...,None],perm)
                else:
                    b = np.full(n,7.)
                    q = np.column_stack((b,b+x[j]))
                    f = Kernel.create(b+np.where(g==0,-2,g),b,np.ones(n),q,np.ones(n),6.)
                    ans,m = f.solve(perm)
                for name in v:
                    self.assertAlmostEqual(v[name][j],ans[name].item(),places=11)
                self.assertEqual((r[j],s[j]),(m["rejects"],m["companion"]))
        df = list(simulate(128,8,1,.05,128))
        self.assertTrue(any(z["method"]=="P150" for z in df))
