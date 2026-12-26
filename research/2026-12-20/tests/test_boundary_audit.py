import unittest

import numpy as np

from experiments.boundary_audit import protect,cases,changes


class BoundaryTest(unittest.TestCase):
    def test_different_labels(self):
        x = np.array([3.95,4.,5.,4.,6.])
        r = np.array([3.,3.95,4.,5.,7.])
        y = np.array([3.,4.,4.,5.,6.])
        actual = changes(x,r,y,5.,5.)
        self.assertEqual((actual["extra_false"],actual["lost_true"]),(1,1))
        fuzzy = changes(x,r,y,3.95,4.)
        self.assertEqual((fuzzy["extra_false"],fuzzy["lost_true"]),(1,0))
        self.assertEqual(changes(x,r,y,4.,4.)["extra_true"],1)
        for mode,n,v in cases(x,r,x,5.,3):
            self.assertEqual(n,5 if mode.startswith("mix_") else 3)
            if mode.startswith("mix_"):
                for t in (3.95,4.,4.95,5.):
                    np.testing.assert_equal(v>=t,r>=t)

    def test_dominance(self):
        rng = np.random.default_rng(87)
        a,r = rng.uniform(-1.,10.,(2,1000))
        for t in (5.,6.,7.):
            x = protect(a,r,t,True)
            for y in np.linspace(t,11.,15):
                self.assertTrue((abs(x-y)<=abs(r-y)).all())
            np.testing.assert_equal(x[r>=t],r[r>=t])
        with self.assertRaises(ValueError):
            protect(a,r,3.95)
