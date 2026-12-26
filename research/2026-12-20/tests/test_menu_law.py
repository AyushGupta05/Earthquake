import unittest
import numpy as np

from experiments.menu_law import Cache,direct,reduced,ranks
from experiments.price_witness import feasible


class MenuLaw(unittest.TestCase):
    def test_posterior_compatibility(self):
        rng = np.random.default_rng(860)
        for k in range(1,11):
            for _ in range(12):
                q = np.c_[rng.integers(-1,4,k),rng.choice([1.,1.5,2.,7.,18.],k)]
                x = rng.integers(-2,6,k).astype(float)
                y = x+rng.integers(0,3,k)
                self.assertAlmostEqual(reduced(x,y,q),direct(x,y,q),places=7)
                val = reduced(x,x,q)
                self.assertAlmostEqual(val,direct(x,x,q),places=7)
                self.assertEqual(val>=-1.e-7,feasible(x,q))

    def test_jumps_ties_and_reuse(self):
        prices = [(.5,2.),(2.,7.),(2.,18.)]
        x = np.array([[0.,1.,1.],[0.,.5,.5],[0.,.5,.5],[0.,2.,2.],[1.,1.,1.]])
        cache = Cache(prices)
        m = cache.audit(x,x)
        self.assertTrue((m["exact"][:3]<0.).all())
        self.assertTrue((m["exact"][3:]>0.).all())
        self.assertTrue((m["tiny"][1:3]>=0.).all())
        for kind,value in m.items():
            self.assertEqual(value[1],value[2])
        z = len(cache.margin)
        np.testing.assert_array_equal(m["exact"],cache.audit(x,x)["exact"])
        self.assertEqual(len(cache.margin),z)
        self.assertAlmostEqual(reduced([0.,1.],[0.,1.],[(2.,1.),(3.,1.)]),0.)
        self.assertAlmostEqual(reduced([2.],[2.],[(2.,3.)]),1.5)

    def test_order(self):
        t = np.array([[0.,-1.,0.,4.,0.,2.],[3.,1.,3.,5.,3.,4.]])
        r = ranks(t)
        np.testing.assert_array_equal(r[0],r[1])
        np.testing.assert_array_equal(r[0],[2,1,2,4,2,3])
        with self.assertRaises(ValueError):
            reduced([1.],[0.],[(1.,2.)])
        with self.assertRaises(ValueError):
            ranks(np.zeros((5,256)))
        with self.assertRaises(ValueError):
            Cache([(0.,.5)])
