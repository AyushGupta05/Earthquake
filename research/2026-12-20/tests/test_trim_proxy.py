"""P136. Strict separations, invariances, primal and dual checks."""
import unittest

import numpy as np

from experiments.trim_proxy import solve, profile
from experiments.trim_checks import compare


class TestTrimProxy(unittest.TestCase):
    def test_empty_and_clipped(self):
        empty = np.zeros((0,3))
        for p,e,w in ((empty,empty,np.empty(0)),([[7.,8.]],[[6.,10.]],[1.]),
                      ([[1.,9.]],[[1.,9.]],[2.])):
            s = solve(p,e,w,6.)
            self.assertEqual(s.fraction,0.)
            self.assertEqual(s.dual,0.)
            self.assertEqual(s.keep.tolist(),[1.]*len(w))
            b = profile(p,e,w,6.,np.arange(len(w)))
            self.assertEqual(b["path"],0.)
        # A small deficit below T can force all of a long movement to be set aside.
        b = profile([[9.]],[[5.9]],[1.],6.,[2])
        self.assertAlmostEqual(b["level"],.1/3.1)
        self.assertAlmostEqual(b["path"],1.)

    def test_lower_bounds(self):
        b = profile([[1.],[3.]],[[2.],[1.]],[1.,1.],6.,[0,1])
        self.assertAlmostEqual(b["level"],1./3.)
        self.assertAlmostEqual(b["separate"],2./3.)
        # The net disadvantage cancels despite disjoint deficits.
        b = profile([[1.],[4.]],[[2.],[3.]],[1.,1.],6.,[0,1])
        self.assertAlmostEqual(b["mean"],0.)
        self.assertAlmostEqual(b["level"],.5)
        b = profile([[2.,1.]],[[1.,2.]],[1.],6.,[0])
        self.assertAlmostEqual(b["separate"],.5)
        self.assertAlmostEqual(b["path"],1.)

    def test_triangle(self):
        p = np.array([[2.,1.,2.],[2.,2.,1.],[1.,2.,2.],[1.,1.,1.]])
        e = np.ones_like(p)
        e[-1] = 2.
        w = np.ones(4)
        b = profile(p,e,w,6.,np.zeros(4,dtype=int))
        self.assertAlmostEqual(b["path"],1./3.)
        self.assertEqual(b["fractional"],3)
        self.assertAlmostEqual(b["sequence"],1.)
        s = solve(p,e,w,6.)
        np.testing.assert_allclose(s.keep,[.5,.5,.5,1.])
        self.assertAlmostEqual(s.fraction,s.dual)
        self.assertAlmostEqual(compare(p,e,w,6.,np.arange(4),True)[2],1./9.)

    def test_group_units_and_invariance(self):
        p = np.array([[3.],[1.],[7.]])
        e = np.array([[1.],[3.],[8.]])
        w = np.array([2.,1.,4.])
        s = solve(p,e,w,6.)
        self.assertAlmostEqual(s.keep[0],.5)
        self.assertAlmostEqual(s.fraction,.2)
        a = solve(10*p-2.,10*e-2.,w/1000.,58.)
        self.assertAlmostEqual(s.fraction,a.fraction)
        i = np.repeat(np.arange(3),w.astype(int))
        u = solve(p[i],e[i],np.ones(len(i)),6.)
        self.assertAlmostEqual(s.fraction,u.fraction)
        self.assertTrue(np.isin(u.keep,[0.,1.]).all())
        for labels in ([0,1,2],["X","Y","Z"]):
            self.assertAlmostEqual(s.fraction,solve(p,e,w,6.,labels).fraction)

    def test_dense_prices(self):
        rng = np.random.default_rng(5531)
        for n in range(2,13):
            p,e = rng.uniform(0.,10.,(2,n,3))
            g = rng.integers(0,6,n)
            w = rng.uniform(.5,8.,n)
            compare(p,e,w,5.,g,True)
            compare(p,p,w,5.,g,True)
            compare(p+7,e+7,w,5.,g,True)

    def test_bad_inputs(self):
        for args in (([1],[2],[1],5.),([[1]],[[1]],[0],2.),
                     ([[1]],[[2]],[1],np.nan),([[1]],[[np.inf]],[1],5.),
                     ([[1]],[[2]],[1],5.,[5,6]),([[1]],[[2]],[1],5.,[np.nan])):
            with self.assertRaises(ValueError):
                solve(*args)


if __name__ == "__main__":
    unittest.main()
