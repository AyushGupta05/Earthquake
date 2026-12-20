import unittest

import numpy as np

from experiments.ordered_pool import train,Audit
from experiments.price_core import build
from experiments.projection import UniformBins


class TestOrderedPool(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build()

    def test_predictions(self):
        rng = np.random.default_rng(705)
        n = 172
        y = rng.uniform(2.,7.,n)
        w = rng.uniform(.2,1.,n)
        h = UniformBins(rng.random((n,101)))
        a = np.sort(rng.uniform(1.,7.,(n,5)),axis=1)
        b = rng.uniform(2.,8.,(n,3))
        r = rng.uniform(2.,6.,n)
        for mode in ("open","two","up"):
            fitted,summary,_ = train(a,b,r,5.,w,y,h,mode,budget=6,maxiter=20)
            self.assertLess(summary["max_gap"],1.)
            pts,maps = fitted.predict(a,b,r,True)
            self.assertTrue((np.diff(maps["ordered"],axis=1)>=-1.e-9).all())
            partial = Audit(fitted)
            for ix in np.array_split(np.arange(n),7):
                q,m = fitted.predict(a[ix],b[ix],r[ix],True)
                partial.add(m,y[ix])
                for k,x in q.items():
                    np.testing.assert_allclose(x,pts[k][ix],atol=1.e-10)
            for row,joined in zip(partial.results(),fitted.audit(maps,y)):
                for k,v in row.items():
                    if k=="policy":
                        self.assertEqual(v,joined[k])
                    else:
                        self.assertAlmostEqual(v,joined[k],places=8)
            if mode!="open":
                for v in pts.values():
                    for edge in (3.95,4.95,5.):
                        np.testing.assert_array_equal(v>=edge,r>=edge)
                    if mode=="up":
                        self.assertTrue((v>=r).all())

    def test_single_vertex(self):
        y = np.linspace(1.,8.,31)
        x = np.full((31,3),3.)
        h = UniformBins(np.ones((31,101)))
        rule,info,_ = train(x,x,x[:,0],5.,np.ones(31),y,h)
        self.assertEqual(info["vertices"],1)
        for forecast in rule.predict(x,x,x[:,0]).values():
            np.testing.assert_allclose(forecast,3.,atol=1.e-11)
