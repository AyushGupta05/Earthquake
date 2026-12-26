import unittest

import numpy as np
from scipy.optimize import minimize_scalar

from experiments.lattice import thresholds
from experiments.price_core import build as build_prices
from experiments.projection import UniformBins
from experiments.student_core import Objective,build
from experiments.student import PRICES,learn
from experiments.student_audit import audit,models


class StudentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build_prices()
        build()

    def test_analytic_leaves(self):
        rng = np.random.default_rng(200)
        n = 173
        f = UniformBins(rng.random((n,101)))
        w = rng.random(n)
        w /= w.sum()
        y = rng.uniform(-1.,11.,n)
        y[:4] = 5.
        x = y[:,None]+rng.normal(size=(n,len(PRICES)))
        x[:4] = 5.
        ids = np.arange(n)%4
        for obs in (0.,.5,1.):
            obj = Objective(f,5.,y,w,PRICES,obs)
            shift = obj.shifts(x,ids,5,rounds=30)
            grad = obj.gradient(x)
            np.testing.assert_array_equal(shift[4],np.zeros(len(PRICES)))
            expected = x+shift[ids]
            self.assertLessEqual(obj.loss(expected),obj.loss(x)+1.e-8)
            p = obs*(y>=5.)+(1.-obs)*(1.-f.prob(5.))
            for i in [0,3]:
                for col in [0,2,6]:
                    r = PRICES[col]
                    def loss(z):
                        lo,hi = thresholds(f,z[:,None],5.)
                        actual = np.abs(z-y)*np.where(y>=5.,r,1.)
                        return (1.-obs)*(lo[:,0]+r*hi[:,0])+obs*actual
                    z = x[:,col]
                    diff = (loss(z+1.e-6)-loss(z-1.e-6))/2.e-6
                    np.testing.assert_allclose(grad[:,col],diff,atol=.0001)
                    def val(step):
                        q = loss(z+step)+.075*(1.+(r-1.)*p)*step**2
                        return np.sum(w*q*(ids==i))
                    trial = minimize_scalar(val,bounds=(-.4,.4),method="bounded",
                                            options={"xatol":1.e-11})
                    self.assertLessEqual(val(shift[i,col]),trial.fun+1.e-7)
            with self.assertRaises(ValueError):
                obj.shifts(x,ids,3)
            with self.assertRaises(ValueError):
                obj.gradient(x[:-1])

    def test_atom_at_origin(self):
        f = UniformBins(np.ones((6,101)))
        y = np.full(6,3.)
        x = np.tile(y[:,None],(1,len(PRICES)))
        obj = Objective(f,5.,y,np.ones(6),PRICES,1.)
        np.testing.assert_array_equal(obj.gradient(x),0.)
        np.testing.assert_array_equal(obj.shifts(x,np.zeros(6,int),1),0.)
        self.assertAlmostEqual(obj.loss(x),-2.)

    def test_deploy_without_teacher(self):
        rng = np.random.default_rng(211)
        n = 720
        f,h,g = (UniformBins(rng.random((n,101))) for _ in range(3))
        y = rng.uniform(1.,8.,n)
        x = rng.normal(size=(n,15))
        s = rng.normal(size=(n,16))
        r = f.quantile(.5)
        for future in (None,g):
            u,log = learn(f,r,5.,x,h,s,y,np.ones(n),np.arange(n)//3,future,steps=5)
            for row in log:
                self.assertLessEqual(row["end"],row["start"]+1.e-10)
                self.assertLessEqual(row["order_cost"],1.e-9)
            pts,menus = u.predict(f,r,x,h,s,True)
            subset = u.predict(f,r,x,include_pool=False)
            self.assertTrue("P25_pool" in pts and "P25_pool" not in subset)
            self.assertTrue("P25" in subset)
            self.assertTrue((subset["P25_up"]>=r).all())
            for name,z in subset.items():
                np.testing.assert_array_equal(z,pts[name])
                self.assertEqual(models(name),3)
            for row in audit(menus,y,5.,u.models["P25_raw"].low):
                if row["method"]!="P25_raw":
                    self.assertEqual(row["crossings"],0)
            if future is None:
                np.testing.assert_array_equal(pts["P25"],pts["P25_future"])
