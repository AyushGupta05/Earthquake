import unittest

import numpy as np

from experiments.assignment_gains import gain,tables,RULES
from experiments.menu_sampling import representatives
from experiments.projection import UniformBins


class Gains(unittest.TestCase):
    def test_distinct(self):
        rng = np.random.default_rng(33)
        n = 60
        law = UniformBins(rng.uniform(.05,1.,(n,12)))
        y = rng.normal(size=n)
        w = rng.uniform(.2,2.,n)
        q = rng.normal(size=(n,6))
        s,report = tables(law,q,y,.1,np.arange(n),w,36,[31])
        self.assertEqual(set(s),set(RULES))
        np.testing.assert_allclose(s["initial"],gain(y,w,q,.1))
        np.testing.assert_allclose(s["main"],s["insert"])
        np.testing.assert_allclose(s["main"],s["adjusted"])
        a,b = tables(law,q,y,.1,np.arange(n),w,36,[31],full=False)
        np.testing.assert_array_equal(a["main"],s["main"])
        self.assertEqual(len(report),1)
        self.assertEqual(b[0]["states"],64)
        self.assertGreater(b[0]["changed_high"],0)
        self.assertGreater(b[0]["all_disp"],0.)

    def test_repeated(self):
        rng = np.random.default_rng(494)
        n = 24
        y = rng.normal(size=n)
        w = rng.uniform(.5,1.,n)
        q = rng.uniform(-.55,.5,(n,4))
        q[:,1]=.75
        law = UniformBins(rng.uniform(.05,1.,(n,12)))
        g = np.arange(n)//4
        s,stats = tables(law,q,y,5.,g,w,42,[801])
        self.assertEqual(len(stats),4)
        truth = np.mean([gain(y[ix],v,q[ix],5.) for ix,v,_ in representatives(g,w,42)],axis=0)
        np.testing.assert_allclose(s["initial"],truth)
        np.testing.assert_allclose(s["adjusted"],gain(y,w,q,5.)+s["main"]-truth)
        for k,a in s.items():
            if k!="insert":
                np.testing.assert_array_equal(a[1],0.)
        self.assertGreater(s["insert"][1,1],0.)
        np.testing.assert_allclose(s["insert"][0],s["main"][0])
        s,_ = tables(law,q,y,5.,g,w,42,[801],allow_insert=False)
        np.testing.assert_array_equal(s["insert"],s["main"])
        s,_ = tables(law,q,y,5.,np.zeros(n),w,42,[801])
        for k,a in s.items():
            np.testing.assert_allclose(a,gain(y,w,q,5.))
        with self.assertRaises(ValueError):
            tables(law,q,y,y.min(),g,w,42,[801],allow_insert=True)
