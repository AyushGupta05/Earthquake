import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.directional import descriptors
from experiments.geometry_audit import models
from experiments.geometry_fit import shapes,fit,apply,auxiliary,sample,locations
from experiments.geometry_policy import matrices,fit as calibrate,FREE,POOL
from experiments.price_core import build
from experiments.projection import UniformBins
from experiments.spectral import descriptors as spectrum


class GeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build()
        rng = np.random.default_rng(24)
        x = rng.normal(size=(503,3,100))
        x[:2,1:] = 0.
        y = rng.uniform(2.,8.,size=len(x))
        distance = rng.uniform(.7,2.1,len(x))
        st = rng.normal(size=(len(x),5))
        u,z = descriptors(x,1),spectrum(x,1)
        with threadpool_limits(limits=1):
            model = fit(u,z,st,y,distance)
            pred = apply(model,u,z,st)
        cls.x,cls.y,cls.station,cls.u,cls.z,cls.model,cls.estimates = x,y,st,u,z,model,pred

    def test_transforms(self):
        a = np.array([[2.,.5,.7],[.3,3.,.2],[.1,-.4,-2.]])
        changed = np.einsum("ij,bjk->bik",a,self.x)
        u,z = descriptors(changed,1),spectrum(changed,1)
        old = auxiliary(self.u,self.z,self.estimates)
        with threadpool_limits(limits=1):
            out = auxiliary(u,z,apply(self.model,u,z,self.station))
        for key in ("full","marginal"):
            before,amp = shapes(self.u,self.z,self.station,key)
            after,_ = shapes(u,z,self.station,key)
            np.testing.assert_allclose(before,after,atol=1.e-9)
            np.testing.assert_array_equal(amp[:2],self.z[:2,0])
            np.testing.assert_allclose(out[key][:,0],old[key][:,0],atol=1.e-9)
        for key in ("full","marginal","direct"):
            np.testing.assert_allclose(out[key][2:,-1]-old[key][2:,-1],
                        np.log10(abs(np.linalg.det(a)))/3.,atol=1.e-8)

    def test_separation(self):
        groups = np.arange(8000)//8
        folds = groups%5
        tr,subset,w,held = locations(folds,0,np.ones(len(folds)),5.)
        remove = subset[::25]
        obs = sample(tr,groups,remove,1024,800)
        self.assertEqual(len(obs),800)
        self.assertEqual(len(np.intersect1d(groups[obs],groups[remove])),0)
        self.assertEqual(len(np.intersect1d(groups[obs],groups[held])),0)
        with self.assertRaises(ValueError):
            sample(tr,groups,tr,12)

    def test_policy(self):
        rng = np.random.default_rng(13)
        f = UniformBins(rng.random((len(self.x),101)))
        r = f.quantile(.5)
        for pooled in [False,True]:
            x = matrices(f,r,5.,self.z,self.station,self.u,self.estimates,pooled)
            self.assertEqual(set(x),set(POOL if pooled else FREE))
            name = "P28_pool" if pooled else "P28"
            with threadpool_limits(limits=1):
                p = calibrate(name,f,r,5.,x[name],self.y,np.ones(len(r)),np.arange(len(r))//4)
                out = p.apply(f,r,x[name])
            self.assertTrue((out[name+"_up"]>=r).all())
            for b in (3.95,4.95,5.):
                for tag in ("_up","_two"):
                    np.testing.assert_array_equal(out[name+tag]>=b,r>=b)
            self.assertEqual(models(name),15 if pooled else 3)
        self.assertEqual(models("path_direct"),0)
