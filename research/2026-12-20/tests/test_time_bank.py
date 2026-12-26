import unittest

import numpy as np

from experiments.replay import median
from experiments.stop_policy import build
from experiments.time_bank import actions,apply,train,NAMES,MODES,Rule
from experiments.time_game import prices


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build()

    def test_bank(self):
        rng = np.random.default_rng(701)
        p = rng.uniform(size=(51,3,101))
        m = rng.exponential(size=p.shape)
        r = median(m)
        e = median(p)
        y = rng.normal(loc=5.,size=len(r))
        w = rng.uniform(.1,1.,size=len(y))
        rows,coeff,dual = train(p,m,r,e,5.,y,w)
        self.assertEqual(set(coeff),set(MODES))
        out = apply(p,r,e,5.,coeff)
        for row in rows:
            key = row["method"]
            ref = Rule(coeff[key],5.)
            for j in range(3):
                np.testing.assert_allclose(out[key][:,j],ref(p[:,j],r[:,j],e[:,j]),atol=1.e-10)
            def field(s):
                return dual[key+"_"+s]
            cost = np.einsum("i,ij->j",field("price_weights"),prices(field("prices")))
            a,b = [np.einsum("i,ij->j",field(k+"_weights"),field("planes_"+k)) for k in ("mean","high")]
            self.assertAlmostEqual(row["upper"],(cost[0]*a+cost[1]*b).max())
            self.assertGreater(row["gap"],-1.e-8)
        # Later features and future forecasts are not consulted for the earlier output.
        p[:,1:] = 1.
        changed = apply(p,r,e,5.,coeff)
        np.testing.assert_array_equal(changed["P71"][:,0],out["P71"][:,0])

    def test_shuffling(self):
        rng = np.random.default_rng(202)
        x = rng.exponential(size=(17,101))
        r = rng.uniform(0.,9.5,17)
        e = rng.uniform(0.,9.5,17)
        a = actions(x,r,e,6.)
        self.assertEqual(a.shape,(len(x),len(NAMES)))
        np.testing.assert_array_equal(a[:,0],r)
        np.testing.assert_array_equal(a[:,1],e)
        np.testing.assert_array_equal(a[:,2],median(x))
        self.assertTrue(np.isfinite(a).all())
        np.testing.assert_allclose(a,actions(x[::-1],r[::-1],e[::-1],6.)[::-1])

    def test_missing_high(self):
        p = np.ones((20,3,101))
        r = median(p)
        rows,weights,cert = train(p,p,r,r,5.,np.zeros(20),np.ones(20))
        self.assertFalse(cert)
        self.assertTrue(all(not d["supported"] for d in rows))
        np.testing.assert_array_equal(apply(p,r,r,5.,weights)["P71"],r)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            Rule([1.],6.)
        with self.assertRaises(ValueError):
            actions(np.zeros((3,101)),np.ones(3),np.ones(3),5.)
        with self.assertRaises(ValueError):
            actions(np.ones((3,101)),np.ones(3),np.ones(4),5.)
