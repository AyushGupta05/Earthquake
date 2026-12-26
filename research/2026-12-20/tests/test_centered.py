import unittest
import numpy as np

from experiments.centered import discrepancy,bank,solve,train,rotate,CENTRAL
from experiments.lattice_rule import RATIOS
from experiments.projection import UniformBins
from experiments.robust_gain import Law
from experiments.spectral import NAMES as SPECTRAL
from experiments.weak_motion import NAMES as MOTION


class CenteredTest(unittest.TestCase):
    def test_integral_identity(self):
        rng=np.random.default_rng(318)
        n=90
        f=UniformBins(rng.uniform(size=(n,13)),lower=1.,width=.4)
        p=rng.uniform(-1.,8.,n)
        y=rng.uniform(-1.,8.,n)
        h=rng.uniform(.001,.6,n)
        def check(step):
            shift=(abs(p-step-y)-abs(p+step-y))/(2.*step)
            left=f.lower+np.arange(f.k)*f.width
            def mae(x):
                a=left-x[:,None]
                b=a+f.width
                return (f.p*(b*abs(b)-a*abs(a))).sum(1)/(.8)
            return shift-(mae(p-step)-mae(p+step))/(2.*step)
        np.testing.assert_allclose(discrepancy(f,p,y,h),check(h),atol=1.e-10)
        np.testing.assert_allclose(discrepancy(f,p,y,h,"richardson"),
                        (4.*check(.5*h)-check(h))/3.,atol=1.e-10)
        np.testing.assert_allclose(discrepancy(f,p,p,h,"sign"),2.*f.prob(p)-1.)
        with self.assertRaises(ValueError):
            discrepancy(f,p,y,0.)
        with self.assertRaises(ValueError):
            discrepancy(f,p,y,h,"unseen")

    def test_two_references(self):
        y=np.array([1.,2.,3.,6.])
        law=Law(UniformBins(np.ones((4,101))),5.,y,np.ones(4),np.ones(4),1.)
        x=np.column_stack((y-.5,y-[.7,.7,.7,.1],y-.05))
        for both,dh in [(False,.45),(True,.05)]:
            coeff,info=solve(law,x,both=both)
            self.assertFalse(info['abstain'])
            self.assertAlmostEqual(info["margin_high"],dh,places=6)
            self.assertAlmostEqual(info["margin_mean"],.45,places=6)
            self.assertGreaterEqual(info["upper"]+1.e-9,np.sqrt(.45*dh))
            self.assertLess(info["gap"],.001)
            np.testing.assert_allclose(x@coeff,y-.05,atol=1.e-7)
        # Either constraint can force a zero product. A null solution uses p.
        for threshold in (5.,8.):
            l=Law(law.f,threshold,y,np.ones(4),np.ones(4),1.)
            coeff,info=solve(l,np.column_stack((y+.05,y,y-.1)),both=True)
            self.assertTrue(info["abstain"])
            self.assertEqual(info["empty"],threshold==8.)
            np.testing.assert_array_equal(coeff,[1.,0.,0.])

    def test_gated_bank(self):
        rng=np.random.default_rng(49)
        f=UniformBins(rng.uniform(size=(40,101)))
        p=f.quantile(.5)+rng.normal(size=f.n)
        r=p-.01
        span=f.quantile(.9)-f.quantile(.1)
        for value in (0.,1.,.16):
            x=bank(f,p,r,5.,span,np.full((f.n,2),value))
            a=x[:,2:2+len(RATIOS)]
            g=x[:,-len(RATIOS):]
            np.testing.assert_allclose(a[:,CENTRAL],f.quantile(.5),atol=1.e-9)
            np.testing.assert_allclose(g,np.minimum(a,p[:,None])+
                                      value*np.maximum(0.,a-p[:,None]))
        with self.assertRaises(ValueError):
            rotate(np.ones((3,2)),np.ones(3),np.ones(3),np.ones(3))

    def test_inner_rotation_and_features(self):
        rng=np.random.default_rng(136)
        n=300
        f=UniformBins(rng.exponential(size=(n,101)))
        r=f.quantile(.45)
        z=rng.normal(size=(n,len(SPECTRAL)))
        st=rng.normal(size=(n,4))
        u=rng.normal(size=(n,len(MOTION)))
        q=rng.uniform(size=(n,2))
        args=(f,r,5.,z,st,u)
        labels=(r+rng.normal(size=n),np.ones(n),np.arange(n)//5,np.full(n,5))
        rules,stats=train(*args,None,*labels)
        out=rules.predict(f,r,z,st,u,None)
        self.assertEqual(set(out),set(a["method"] for a in stats)|{"P35_median"})
        np.testing.assert_array_equal(out["P35"],out["P35_motion"])
        with self.assertRaises(ValueError):
            rules.predict(f,r,z,st,u,q)
        single,_=train(*args,q,*labels,single=True)
        a=single.predict(f,r,z,st,u,q)
        self.assertEqual(set(a),{"P35_three"})
        self.assertTrue(np.isfinite(a["P35_three"]).all())
        for bad in (np.full_like(q,-.5),q[:,:1],np.full_like(q,np.nan)):
            with self.assertRaises(ValueError):
                single.predict(f,r,z,st,u,bad)


if __name__=="__main__":
    unittest.main()
