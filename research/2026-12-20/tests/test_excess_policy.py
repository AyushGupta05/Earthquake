import unittest
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from experiments import exchange_policy as old
from experiments import yardstick
from experiments.menu_policy import gain_audit, fit as prior_menu
from experiments.excess_policy import ALL, NEW, fit
from experiments.excess_audit import forecast, predict
from experiments.projection import UniformBins
from experiments.spectral import NAMES as SPEC


def inputs(n=192):
    rng = np.random.default_rng(19400)
    station,spec = rng.normal(size=(n,4)),rng.normal(size=(n,len(SPEC)))
    h = rng.random((n,101))
    p = UniformBins(h).quantile(.5)
    r = p+rng.normal(size=n)
    b = yardstick.block(h,r,p,p-.2,5.,station,spec,rng.normal(size=(n,7)))
    return b,old.view(b,5.,station,spec),p+.6*rng.normal(size=n),rng.uniform(.4,2.,n),np.arange(n)//6


class Policies(unittest.TestCase):
    def test_control_and_refit(self):
        b,x,y,w,g = inputs()
        with threadpool_limits(1):
            prior,_ = old.train(b,x,y,w,g,5.)
            a,rows,info = fit(b,x,y,w,g,5.)
            self.assertEqual(set(a.gains),set(ALL))
            self.assertEqual({z["method"] for z in rows},set(ALL))
            self.assertEqual(len(info),24)
            z,_,_ = prior_menu(b,x,y,w,g,5.)
            for k in old.MAIN:
                np.testing.assert_allclose(z.gains[k],a.gains[k],atol=1.e-12)
            for oldkey,newkey in [("P150_posterior","P164_pool_all_records"),
                                   ("P150_warped","P164_all_records")]:
                np.testing.assert_allclose(z.gains[oldkey],a.gains[newkey],atol=1.e-12)
            np.testing.assert_allclose(z.gains["P150_observed"],a.gains["P164_initial"],
                                       atol=1.e-12)
            for item in info:
                self.assertGreaterEqual(item["high_variance"],0.)
                self.assertGreaterEqual(item["all_variance"],0.)
                for name in ("all_share","high_share"):
                    self.assertGreaterEqual(item[name],0.)
                    self.assertLessEqual(item[name],1.)
                self.assertLess(item.get("gap",0.),1.e-10)
            # Repeated stations make the matched analytical estimates distinct.
            self.assertGreater(np.linalg.norm(a.gains["P164_supplied"]-
                                              a.gains["P164_all_records"]),1.e-5)
            self.assertEqual(NEW[0],"P164")
            expected_measure = (.5*a.gains["P145_observed"]+.25*a.gains["P164_pool_all_records"]
                                +.25*a.gains["P164_all_records"])
            np.testing.assert_allclose(a.gains["P145_law"],expected_measure,atol=1.e-12)
            self.assertEqual(a.plans["P145_law"],prior.plans["P145_law"])
            expected = prior.predict(b,x)
            q,result = a.predict(b,x)
            trial,one = a.predict(b.part([97]),{k:v[[97]] for k,v in x.items()})
            np.testing.assert_allclose(trial[0],q[97],atol=1.e-12)
            for k in old.MAIN:
                np.testing.assert_array_equal(result[k],expected[k])
            for k in ALL:
                self.assertAlmostEqual(result[k][97],one[k][0],places=11)
            for row in gain_audit(a,q,y):
                key = row["method"]
                diff = abs(q[:,0]-y)-abs(result[key]-y)
                self.assertAlmostEqual(row["actual_point"],diff.mean())
                self.assertAlmostEqual(row["actual_point_high"],(diff*(y>=5.)).mean())
                delta = a.gains[key][0]-np.mean(
                    abs(q[:,[0]]-y[:,None])-abs(q-y[:,None]),axis=0)
                loss = np.mean((delta[None,:]-delta[:,None])**2)
                self.assertAlmostEqual(row["contrast_mse"],loss)
            for row in gain_audit(a,q,np.full(len(y),4.)):
                self.assertEqual(row["actual_point_high"],0.)
            self.assertEqual(set(NEW),set(ALL)-set(old.MAIN))

    def test_roles(self):
        role = SimpleNamespace(panel=np.array([0,1]),test=np.array([1,2]),testfold=0)
        with self.assertRaises(ValueError):
            predict("stead",role,None,None,None,[2,4],[0,1],0,{},np.arange(2))
        role.test = np.array([2,3])
        refs = {"mix":np.zeros((2,3))}
        with self.assertRaises(ValueError):
            forecast("stead","archive",refs,np.zeros(4),np.array([2,1,2,3]),None,
                     [(role,np.arange(2),None,None)],{})
        with self.assertRaises(ArithmeticError):
            forecast("stead","archive",refs,np.zeros(4),np.arange(4),None,[],{})
