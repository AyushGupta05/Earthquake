import unittest
import numpy as np

from experiments.price_core import build
from experiments.projection import UniformBins
from experiments.strong_controls import calibrate,dense,product,refits
from experiments.strong_benchmark import counts


class StrongTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build()

    def test_independent_targets(self):
        rng=np.random.default_rng(722)
        n=110
        x=rng.normal(size=(n,3)).astype("f4")
        y=rng.uniform(4.,14.,n)
        start=np.arange(91)
        te=np.arange(91,n)
        cuts={s:np.quantile(s*y[start],.95) for s in (1,-1)}
        rows=refits(x,y,start,te,12,3,cuts)
        y[te]=1.e8
        repeat=refits(x,y,start,te,12,3,cuts)
        self.assertEqual(len(rows[1]),13)
        for s,a in rows.items():
            for k,v in a.items():
                np.testing.assert_allclose(v,repeat[s][k],rtol=1.e-10,atol=1.e-10)
            self.assertTrue((s*(a["forest_cost8"]-a["forest_cost2"])>=-1.e-9).all())
        np.testing.assert_allclose(rows[1]["RF64"],rows[-1]["RF64"])
        self.assertTrue((dense(y[start])>0.).all())

    def test_calibration_counts(self):
        x=np.arange(25,dtype="f4")[:,None]
        y=np.arange(25,dtype=float)
        rows=counts(x,y,"sample")
        self.assertEqual(len(rows),20)
        self.assertTrue(any(q["empty_cal"] for q in rows))
        for row in rows:
            self.assertEqual(row["n_training"]+row["n_cal"]+row["n_test"],25)
            self.assertEqual(row["empty_cal"],row["n_high_cal"]==0)
            self.assertEqual(row["rounding"],0)

    def test_price_and_students(self):
        rng=np.random.default_rng(245)
        x=rng.normal(size=(201,4)).astype("f4")
        va=np.arange(150)
        te=np.arange(151,201)
        y=np.abs(x[va,1]).astype(float)+8.
        p,h,k=(rng.uniform(size=(len(x),101)) for _ in range(3))
        for t in (9.,14.5):
            out=calibrate(x,y,va,te,p,h,k,t)
            self.assertTrue(np.isfinite(list(out.values())).all())
            self.assertTrue((out["cal_residual_protected"]>=out["pool"]).all())
            if t>y.max():
                np.testing.assert_array_equal(out["price_pool"],out["pool"])
                np.testing.assert_array_equal(out["price_base"],out["reference"])
        with self.assertRaises(ValueError):
            calibrate(x,y,va,va,p,h,k,7.)
        q=UniformBins(np.ones((4,101)))
        y=np.array([1.,2.,6.,7.])
        v=np.column_stack((y-1.,y,y+1.))
        np.testing.assert_allclose(product(y,5.,v,v,0,q,1.),y)


if __name__=="__main__":
    unittest.main()
