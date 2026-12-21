import unittest
from collections import defaultdict

import numpy as np

from experiments.edge_checks import example, oracle, recursion, sign_radii, stations
from experiments.edge_oracle import estimate, radius


class Checks(unittest.TestCase):
    def test_local_information(self):
        prob,y,h = stations(shift=.4)
        self.assertTrue((np.abs(h[:,2])>0).all())
        self.assertTrue((y[:,2]==0).all())
        np.testing.assert_allclose(prob@(y-h),0.,atol=1.e-14)
        np.testing.assert_allclose(y,-y[:,[0,4,3,2,1]])
        np.testing.assert_allclose(h,-h[:,[0,4,3,2,1]])
        o = oracle(*stations())
        self.assertAlmostEqual(o["actual"],.8)
        self.assertAlmostEqual(o["best_scalar"],.32)
        self.assertAlmostEqual(o["best_pair"],.248576)
        self.assertLess(o["projected"],o["best_pair"])
        self.assertEqual((o["smallest"],o["largest"]),(0.,1.))

    def test_unbiased(self):
        rows = {r["method"]:r for r in example((.8,.4),.4,.4,3)}
        self.assertLess(rows["pair"]["bias"],1.e-12)
        self.assertGreater(rows["pair"]["main_discarded"],0.)
        self.assertEqual(rows["pair"]["paths"],512)
        x = list(example((.8,.4),.4,0.,3,128))
        self.assertFalse(x[0]["null"])
        for args in (dict(r=(1.1,0.)),dict(shift=-1.),dict(model=np.nan)):
            with self.assertRaises(ValueError):
                stations(**args)

    def test_signed_kernel(self):
        # Check all-positive hits interspersed with zeros. The rejected
        # signs, not the accepted sum, enter the final estimate.
        n = 256
        b = sign_radii(n,n)
        self.assertEqual(np.flatnonzero(b<np.arange(n+1))[0],29)
        for k in (0,1,29,62,n):
            self.assertAlmostEqual(radius(n,1.,k,5.*k/8.),b[k])
        for sign in (-1.,1.):
            y = np.column_stack((np.zeros(n),np.full(n,sign)))
            z,log = estimate(y,np.zeros_like(y),[np.arange(n)],1.)
            est,risk,reject,_ = recursion(n,1.,sign)
            self.assertAlmostEqual(est,z["pair"][1])
            self.assertAlmostEqual(risk,(est-sign)**2)
            self.assertAlmostEqual(reject,log[0]["rejected"]/n)
            self.assertGreater(reject,0.)

    def test_full_signed_chain(self):
        # Direct enumeration of (accepted total, rejected total) for
        # all hit counts without the recursion's moment shortcut.
        n,pi,rho = 47,.9,.8
        b = sign_radii(n,n)
        state = {(0,0):1.}
        rows = []
        for k in range(n+1):
            rows.append(sum(p*(v/n-pi*rho)**2 for (s,v),p in state.items()))
            temp = defaultdict(float)
            for (s,v),p in state.items():
                for d in (-1,1):
                    nxt = (s+d,v) if abs(s)<=b[k] else (s,v+d)
                    temp[nxt] += p*(1.+rho*d)*.5
            state = temp
        # Independently construct the count law by convolution.
        count = np.array([1.])
        for _ in range(n):
            count = np.convolve(count,[1.-pi,pi])
        pos = recursion(n,pi,rho)
        neg = recursion(n,pi,-rho)
        self.assertAlmostEqual(count@rows,pos[1],places=12)
        self.assertGreater(pos[2],0.)
        self.assertAlmostEqual(pos[0],-neg[0])
        self.assertAlmostEqual(pos[1],neg[1])
        self.assertLessEqual(recursion(2048,.05,.25)[3],1.e-14)
