import unittest
import numpy as np

from experiments.probe import warp,expected,observed,probe_size,design,fit,VIEWS
from experiments.projection import UniformBins
from experiments.spectral import descriptors,projector,contrast,RAW,NAMES


class ProbeTest(unittest.TestCase):
    def test_warp_identity_and_fraction(self):
        rng=np.random.default_rng(71)
        f=UniformBins(rng.exponential(size=(128,50)),lower=-2.,width=.2)
        r=rng.uniform(-2.,5.5,f.n)
        d=probe_size(f,r,5.)
        for value in (-1.,0.,1.,rng.uniform(-1.,1.,f.n)):
            h=warp(f,value)
            theta=f.vector(value)
            g=f.cdf-theta[:,None]*f.cdf*(1.-f.cdf)
            np.testing.assert_allclose(h.cdf,g,rtol=0.,atol=2.e-15)
            for use_sign in (True,False):
                slope=expected(warp(f,1.),r,d,use_sign)-expected(f,r,d,use_sign)
                np.testing.assert_allclose(expected(h,r,d,use_sign),expected(f,r,d,use_sign)+theta*slope,
                                           atol=1.e-10,rtol=0.)
        y=rng.uniform(-1.,6.,f.n)
        change=d*(1.-2.*observed(y,r,d))
        np.testing.assert_allclose(change,np.abs(y-r-d)-np.abs(y-r),atol=1.e-12)
        self.assertTrue((d[r>=4.95]==0.).all())
        with self.assertRaises(ValueError):
            warp(f,-1.1)

    def test_spectral_invariance(self):
        rng=np.random.default_rng(24)
        for d in (1,3,5):
            f,_,_,_=projector(d)
            a=rng.normal(size=(11,len(f)))
            disturbance=3.7+np.log(f)-.4*f
            np.testing.assert_allclose(contrast(a,d)[1],contrast(a+disturbance,d)[1],atol=1.e-11)
            v=rng.normal(size=(8,3,d*100))
            q=np.linalg.qr(rng.normal(size=(3,3)))[0]
            more=np.einsum("ij,njk->nik",q,v)*35.
            base=descriptors(v,d)
            other=descriptors(more,d)
            self.assertEqual(base.shape,(8,len(NAMES)))
            np.testing.assert_allclose(base[:,1:],other[:,1:],atol=5.e-11)
            np.testing.assert_allclose(base[:,0]+np.log10(35.),other[:,0],atol=1.e-11)
            self.assertTrue(np.isfinite(descriptors(v*0.,d)).all())
            with self.assertRaises(ValueError):
                descriptors(v[:,:,1:],d)

    def test_training_isolation(self):
        rng=np.random.default_rng(713)
        n=512
        f=UniformBins(rng.uniform(size=(n,101)))
        r=rng.uniform(1.,4.,n)
        x=design(f,r,5.,rng.normal(size=(n,len(NAMES))),rng.normal(size=(n,4)))
        self.assertEqual(x["P15"].shape[1]-x["raw"].shape[1],len(NAMES)-len(RAW))
        for name in VIEWS:
            reg=fit(f,r,5.,x,np.full(n,5.),np.ones(n),name)
            revised,theta=reg.predict(f,x)
            self.assertGreater(np.mean(theta),0.)
            self.assertTrue(np.all(abs(theta)<=.5))
            self.assertGreater(np.mean(revised.quantile(.5)-f.quantile(.5)),0.)
        no=fit(f,r*0.+5.,5.,x,np.zeros(n),np.ones(n),"P15")
        self.assertIsNone(no.tree)


if __name__=="__main__":
    unittest.main()
