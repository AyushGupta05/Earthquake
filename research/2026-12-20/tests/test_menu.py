import itertools
import unittest

import numpy as np
from scipy.optimize import isotonic_regression

from experiments.landmark import PRICES
from experiments.menu_projection import audit,band_projection,chain,repair,scalar,train
from experiments.projection import UniformBins


class MenuTest(unittest.TestCase):
    def test_chain(self):
        rng = np.random.default_rng(818)
        for d in range(1,13):
            w = np.exp(rng.normal(size=d))
            x = rng.normal(size=(50,d))
            x[:4].sort(axis=1)
            got = chain(x,w)
            np.testing.assert_array_equal(got[:4],x[:4])
            np.testing.assert_allclose(got,[isotonic_regression(row,weights=w).x for row in x],
                                       rtol=1.e-11,atol=1.e-13)

    def test_enumeration(self):
        x = np.array(list(itertools.product([-1.,0.,1.,2.,3.],repeat=5)))
        b = np.array([0.,2.])
        w = np.array([[3.,1.,1.,2.,4.],[3.,2.,3.,8.,20.],[3.,3.,6.,24.,80.]])
        output = band_projection(x,b,w)
        self.assertFalse((np.diff(output,axis=1)<-1.e-10).any())
        for y in [-3.,-1.,-.5,0.,.5,1.,1.5,2.,2.5,3.,5.]:
            weight = w[np.searchsorted(b,y,"right")]
            for power in [1,1.5,2,3]:
                delta = np.abs(output-y)**power-np.abs(x-y)**power
                self.assertLessEqual(np.sum(delta*weight,axis=1).max(),1.e-9)
        with self.assertRaises(ValueError):
            band_projection(x,b,w[::-1])

    def test_ordered_risk(self):
        rng = np.random.default_rng(529)
        x = rng.normal(size=(2000,len(PRICES)))
        y = rng.normal(size=len(x))
        res = repair(x,.1)
        report = list(audit(res,y,.1))
        self.assertEqual(len(report),35)
        for k in ("split","landmark"):
            total = next(row for row in report if row["policy"]==k and row["price"]=="sum")
            self.assertEqual(total["worse"],0)
            self.assertGreater(total["better"],0)
            self.assertEqual(total["crossings"],0)
        self.assertGreater(abs(res["split"]-res["landmark"]).max(),.01)

    def test_wrong_weighting(self):
        menu = repair(np.array([[9.,7.,6.,6.,6.,6.]]),5.)
        diff = {row["policy"]:row["score"]-row["old"] for row in
                audit(menu,[5.5],5.) if row["price"]=="sum"}
        self.assertGreater(diff["sort"],0.)
        self.assertGreater(diff["pava"],0.)
        self.assertLessEqual(diff["split"],1.e-10)
        self.assertLessEqual(diff["landmark"],1.e-10)

    def test_shrunk_predictions(self):
        rng = np.random.default_rng(2811)
        f = UniformBins(rng.random((360,101)))
        y = rng.uniform(-.3,8.,len(f.p))
        x = rng.normal(size=(len(y),10))
        model = train(f,x,5.,y,np.ones(len(y)))
        menus = model.predict(f,x)
        r = rng.uniform(3.,5.1,len(y))
        points = scalar(menus,r,5.)
        np.testing.assert_array_equal(points["P22"],menus["fit"]["landmark"][:,2])
        self.assertTrue((points["P22_up"]>=r).all())
        for t in [3.95,4.95,5.]:
            for key in ("P22_up","P22_half_two","P22_two"):
                np.testing.assert_array_equal(points[key]>=t,r>=t)
