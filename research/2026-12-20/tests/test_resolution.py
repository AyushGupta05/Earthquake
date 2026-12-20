import unittest

import numpy as np
from experiments.resolution import adjust,interval,admissible


class Tests(unittest.TestCase):
    def test_grid(self):
        p=np.array([.011,.067,.054,-.04])
        a=p+.08
        x=adjust(p,a,10.,.03,.01)
        np.testing.assert_allclose(x["P42_continuous"],p+.03)
        np.testing.assert_allclose(x["P42"],[0.,.1,.1,0.])
        np.testing.assert_allclose(x["P42_first"],[.03,.13,.13,.03])
        np.testing.assert_allclose(adjust(p,a,0.,0.,0.)["P42"],p)
        with self.assertRaises(ValueError):
            adjust(p,a,0.,-1.,.1)

    def test_paths(self):
        rng=np.random.default_rng(272)
        for i in range(120):
            y,a,b,c,d=rng.normal(size=(5,25))
            if i%2==0:
                c=a
            if i%3==0:
                d=c
            if i%5==0:
                y[:3]=a[:3]
            u=np.linspace(.0001,.9999,600)
            values=abs(y[:,None]-a[:,None]-(b-a)[:,None]*u).mean(0)
            limit=min(abs(y-c).mean(),abs(y-d).mean())
            res=interval(y,a,b,c,d,False)
            np.testing.assert_array_equal(values<=limit,(u>=res.left)&(u<=res.right))
            self.assertLessEqual(res.minimum,values.min()-limit+1.e-10)
            hi=y>=0.
            q=admissible(y,hi,a,b,c,d)
            high=abs(y[hi,None]-a[hi,None]-(b-a)[hi,None]*u).mean(0)
            allowed=(values<=limit)&(high<min(abs(y-c)[hi].mean(),abs(y-d)[hi].mean()))
            np.testing.assert_array_equal(allowed,(u>=q["left"])&(u<=q["right"])&q["admissible"])

    def test_constant(self):
        p=np.array([1.,1.,3.])
        y=np.array([1.,2.,2.])
        high=y==2.
        self.assertFalse(admissible(y,high,p,p,p,p)["admissible"])
        self.assertTrue(admissible(y,high,y,y,p,p)["admissible"])
        self.assertTrue(admissible(y,high,p,y,p,p)["admissible"])
        s=interval(y,p,y,y,y,False)
        self.assertAlmostEqual(s.left,1.)
        self.assertAlmostEqual(s.right,1.)


if __name__=="__main__":
    unittest.main()
