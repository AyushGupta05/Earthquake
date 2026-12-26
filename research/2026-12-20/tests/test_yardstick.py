import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.landmark import block_split
from experiments.spectral import NAMES
from experiments.yardstick import (CANDIDATES, OPTIONS, block, crossfit, fit, level,
                                   combination, interpolate, residual)


def example():
    rng = np.random.default_rng(15)
    n = 240
    p = rng.random((n,101))
    r = rng.uniform(2.,6.,n)
    e = r+rng.normal(size=n)
    x = block(p,r,r+.1,e,5,rng.normal(size=(n,4)),rng.normal(size=(n,len(NAMES))),
              rng.normal(size=(n,3)))
    return x, r+rng.normal(size=n), rng.uniform(.2,1.,n),np.arange(n)//8


class TestSelectors(unittest.TestCase):
    def test_zero_target(self):
        y = np.array([1.,2.,5.,6.])
        x = np.full(4,3.)
        a,w = residual("zero",y,x,5,np.ones(4),4)
        np.testing.assert_array_equal(a,[0,0,2,3])
        np.testing.assert_array_equal(w,[.4,.4,1.6,1.6])
        self.assertEqual(level(np.array([.8,.2]),np.ones(2)),.2)

    def test_empty_tail(self):
        y = np.ones(4)
        oof = {"old":y+2,"best":y+.2}
        a = combination(oof,y,y,4,"old",list(oof))
        np.testing.assert_array_equal(interpolate(oof,a),oof["best"])

    def test_pareto_selection(self):
        y = np.array([0.,1.,2.,3.])
        oof = {"r":y-1,"bulk":y.copy(),"high":y.copy()}
        oof["bulk"][-1] -= 1.
        oof["high"][:-1] += 1.5
        a = combination(oof,y,np.ones(4),3,"r",list(oof))
        err = abs(interpolate(oof,a)-y)
        self.assertLess(err.mean(),1.)
        self.assertLess(err[-1],1.)
        self.assertEqual(set(a[:2]),{"bulk","high"})
        self.assertEqual(set(OPTIONS),{"P133","P133_pool","P133_zero"})

    def test_group_deletion(self):
        x,y,w,g = example()
        ids = np.flatnonzero(block_split(g)==0)
        y2 = y.copy()
        y2[ids] += 3.
        with threadpool_limits(1):
            a,b = (crossfit(x,m,w,5.,g) for m in (y,y2))
            self.assertEqual(set(a),set(CANDIDATES))
            for key in a:
                np.testing.assert_array_equal(a[key][ids],b[key][ids])
            h = fit(x,y,5.,w)
            q = h.predict(x)
            one = h.predict(x.part(np.array([3])))
            for key in q:
                self.assertAlmostEqual(q[key][3],one[key][0],places=10)
            with self.assertRaises(ValueError):
                fit(x,y,5.,w*0)


if __name__ == "__main__":
    unittest.main()
