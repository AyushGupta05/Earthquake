import unittest
import numpy as np
from scipy.optimize import minimize_scalar

from experiments.local_direction import balance,scale_grid,snap,summaries,fit
from experiments.local_direction_audit import predict_basis
from experiments.screen import HEADS
from experiments.projection import UniformBins


class LocalTest(unittest.TestCase):
    def test_closed_form(self):
        rng=np.random.default_rng(778)
        for _ in range(300):
            d=rng.integers(2,31)
            x=rng.normal(size=(d,d))
            g=np.einsum("ij,ik->jk",x,x)+np.eye(d)*.01
            a,b=rng.normal(size=(2,d))
            step,base,note=balance(g,a,b)
            other=np.linalg.solve(g,b)
            np.testing.assert_allclose(base,np.linalg.solve(g,a),rtol=1.e-8,atol=1.e-10)
            m,n=np.sqrt(a@base),np.sqrt(b@other)
            c=note["cos"]
            def fraction(z):
                gain=a@z-.5*np.einsum("i,ij,j->",z,g,z)
                return min(gain/(.5*m*m*(1.-min(c,0.)**2)),b@z/(m*n*(1.+c)))
            def neg(t):
                return -fraction(base+(m/n)*t*other)
            alt=minimize_scalar(neg,bounds=(0.,1.),method="bounded",options={"xatol":1.e-12})
            self.assertGreaterEqual(note["ratio"]+1.e-7,-alt.fun)
            self.assertAlmostEqual(fraction(step),note["ratio"],places=7)
            self.assertGreater(a@step-.5*np.einsum("i,ij,j->",step,g,step),0.)
            self.assertGreater(b@step,0.)
        a=np.array([1.,0.])
        for b in (-a,a*0.):
            step,_,note=balance(np.eye(2),a,b)
            np.testing.assert_array_equal(step,0.)
            self.assertTrue(note["zero"])
        with self.assertRaises(ValueError):
            balance(np.ones((3,3)),a,a)

    def test_high_gradient(self):
        rng=np.random.default_rng(4)
        f=UniformBins(rng.uniform(size=(2500,101)))
        p=f.quantile(.5)
        threshold=rng.uniform(1.,8.,f.n)
        ft=f.prob(threshold)
        def loss(z):
            return np.where(z<=threshold,(1.-ft)*(threshold-z),
                    2.*(f.integral(z)-f.integral(threshold))-(1.+ft)*(z-threshold))
        eps=1.e-5
        measured=(loss(p-eps)-loss(p+eps))/(2.*eps)
        np.testing.assert_allclose(measured,np.minimum(ft,1.-ft),atol=2.e-9)

    def test_panels(self):
        rng=np.random.default_rng(439)
        n=600
        bank={k:rng.random((n,2,101)) for k in HEADS}
        st=rng.normal(size=(n,4))
        z,u=(rng.normal(size=(n,2,7)) for _ in range(2))
        ids=np.arange(n)
        data,mix,r=predict_basis(bank,ids,1,st,z,u,5.,ids)
        tr,te=ids[:400],ids[400:]
        y=data.p+.2*rng.standard_normal(n)
        w=np.ones(len(tr))
        model,stats=fit(data.subset(tr),y[tr],w)
        self.assertEqual(len(stats),6)
        out=model.predict(data.subset(te))
        for key,v in out.items():
            self.assertTrue(np.isfinite(v).all())
            self.assertTrue((abs(v-data.p[te])<=.5*data.s[te]+1.e-12).all(),key)
        f=summaries(np.mean(list(bank.values()),axis=0)[:,1],r,5.,st,z[:,1],u[:,1])
        v=model.predict(f.subset(te))
        self.assertEqual(set(v),{"P37_sensor","P37_snap","P37_posterior"})
        np.testing.assert_allclose(v["P37_sensor"],out["P37_sensor"])
        for mode in ("split","three"):
            policy,stats=fit(data.subset(tr),y[tr],w,mode)
            self.assertEqual(set(policy.predict(data.subset(te))),{"P37_"+mode})
        with self.assertRaises(ValueError):
            fit(data.subset(te),y[tr],w)
        with self.assertRaises(ValueError):
            summaries(mix,r,5.,st,z[:,1],u[:,1],{})

    def test_rounding(self):
        self.assertEqual(scale_grid(np.array([1.,2.2,1.3],dtype="f4")),10.)
        self.assertEqual(scale_grid(np.array([1.,2.21,1.3],dtype="f4")),100.)
        self.assertEqual(scale_grid(np.array([1.,2.212,1.3])),1000.)
        self.assertEqual(scale_grid(np.array([1.,2.21269,1.3])),0.)
        np.testing.assert_allclose(snap(np.array([.21,.49,2.71]),10.),[.2,.5,2.7])


if __name__=="__main__":
    unittest.main()
