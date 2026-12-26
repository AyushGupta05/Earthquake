import unittest

import numpy as np
import pandas as pd

from experiments.revision_benchmark import learn,prepare,stress


class TestRevisionBenchmark(unittest.TestCase):
    def test_bounds_and_different_anchors(self):
        x = np.array([[3.,10.,1.],[7.,8.,6.],[6.,3.,5.]])
        np.testing.assert_array_equal(prepare(x,6.,False,"pool"),x[:,[2,0,1]])
        y = prepare(x,6.,True,"reference")
        np.testing.assert_allclose(y[0],[3.,5.85,2.75])
        np.testing.assert_allclose(y[1:],[3*[7.],3*[6.]])
        with self.assertRaises(ValueError):
            prepare(x,6.,True,"unknown")

    def test_fallback_and_nontrivial_rule(self):
        y = np.linspace(4.,12.,120)
        banks = np.column_stack((y-1.,y+.01,y-.25))
        test = np.array([[7.,10.,8.],[11.,12.,12.]])
        p,fits = learn(banks,test,y,9.)
        self.assertGreater(p["P46"][0],7.)
        self.assertLess(p["P46"][0],9.)
        self.assertEqual(p["P46"][1],11.)
        self.assertTrue(all(np.isfinite(q["gap"]) for q in fits))
        p,fits = learn(banks,test,y,30.)
        np.testing.assert_array_equal(p["P46"],test[:,0])
        np.testing.assert_array_equal(p["P46_pool"],test[:,-1])
        self.assertTrue(all(v["abstain"] for v in fits))

    def test_shift_and_scale(self):
        y = np.array([-2.,-1.,0.,2.])
        scale = np.array([2.,1.,2.,1.])
        for sign in [-1,1]:
            cut = np.array([1.,2.,1.,2.])
            raw = sign*(y*scale+cut)
            data = pd.DataFrame(dict(y=raw,cut=cut,sign=sign,id=np.arange(4),seed=3,
                  fold=[1,2,1,2],tail=y>=0.,reference=raw-sign*scale,
                  repaired=raw,deteriorated=raw+sign*scale*np.array([2.,0.,1.,3.])))
            rows = stress(data,scale,"reference")
            self.assertAlmostEqual(rows[0]["adverse"],-1.)
            self.assertEqual(rows[1]["tail"],1.)
            self.assertAlmostEqual(rows[2]["adverse"],-.95)
            self.assertEqual([r["robust"] for r in rows],[True,False,True,False])
            with self.assertRaises(ValueError):
                stress(data,np.zeros(4),"reference")
            with self.assertRaises(ValueError):
                stress(data.assign(id=0),scale,"reference")
