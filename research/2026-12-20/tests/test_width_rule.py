import json
import unittest

import numpy as np

from experiments.width_rule import Narrow,budget,compare,estimate,restrict


class WidthTest(unittest.TestCase):
    def test_budget(self):
        a,b = np.zeros(9),np.ones(9)
        ix = np.arange(9)
        self.assertAlmostEqual(budget(a,b,b,ix,ix==8)[0],1./3.)
        self.assertAlmostEqual(budget(a,b,b,ix,ix<4)[0],2./3.)
        self.assertEqual(budget(a,b,b,ix*0,ix<4)[0],1.)
        self.assertEqual(budget(a,b,b,ix,ix<0)[0],0.)
        self.assertEqual(budget(a,a,b,ix,ix>0)[0],0.)
        with self.assertRaises(ValueError):
            budget(a,b,b,ix,ix)

    def test_bounds_and_export(self):
        g = np.random.default_rng(42)
        a,b,y,w = g.random((4,153))*5.
        seq = np.arange(len(a))//4
        t = 4.8
        c,_,_,_ = estimate(a,b,y,w,seq,t,.3)
        revived = Narrow.restore(json.loads(json.dumps(c.export())))
        x,z = g.uniform(-1.,10.,(2,200))
        pred = c.predict(x,z)
        np.testing.assert_array_equal(pred,revived.predict(x,z))
        lo,hi = restrict(x,z,.3,c.radius)
        self.assertTrue((pred>=np.minimum(lo,hi)).all())
        self.assertTrue((pred<=np.maximum(lo,hi)).all())
        self.assertTrue((c.predict(x,z,"lower")<=c.predict(x,z,"upper")).all())
        flat = estimate(a,b,y,w,seq,8.,.3)[0]
        np.testing.assert_allclose(flat.predict(x,z),.7*x+.3*z)
        out,_,info = compare(a,b,y,w,seq,t,.7,.3,(x,z),pred)
        np.testing.assert_array_equal(out["P80"],pred)
        self.assertLessEqual(info["restricted"],info["all_unit"]+1.e-12)

    def test_repetition(self):
        rng = np.random.default_rng(172)
        a,b,y = rng.random((3,24))
        w = np.ones(len(y))
        group = np.arange(len(y))
        def fit(k):
            return estimate(*(np.repeat(v,k) for v in (a,b,y,w,group)),.85,.4)[0]
        np.testing.assert_allclose(fit(1).predict(a,b),fit(6).predict(a,b),atol=1.e-10)
