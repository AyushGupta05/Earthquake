import unittest
import numpy as np
from scipy.optimize import minimize_scalar

from experiments.price_core import Market,build as core
from experiments.price_frontier import endpoints
from experiments.projection import UniformBins
from experiments.uncross import build,uncross,Crossing
from experiments.uncross_plan import train


class UncrossTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build()
        core()

    def test_arbitrary_intervals(self):
        rng=np.random.default_rng(713)
        for repetition in range(120):
            n,d=rng.integers(2,130),rng.integers(1,11)
            t=5.
            f=UniformBins(rng.random((n,101)))
            y=rng.uniform(-1,12,n)
            y[0]=t
            w=rng.random(n)
            w[1::4]=0.
            m=Market(f,t,y,w,[0.,.4,1.][repetition%3])
            x=rng.uniform(-1.,12.,(n,d))
            x[1::5]=t
            if repetition%7==0:
                x=np.sort(x)
            edges=np.r_[0.,np.sort(rng.choice(np.linspace(0.,1.,31),d-1)),1.]
            for simple in [True,False]:
                z,plan,report=uncross(m,x,edges,simple)
                self.assertLessEqual(report["maximum"],1.e-10)
                if simple:
                    self.assertEqual(report["interior"],0)
                np.testing.assert_array_equal(z,plan.predict(x))
                np.testing.assert_allclose(z,plan.portable(x),atol=1.e-12)
                if repetition%7==0:
                    np.testing.assert_allclose(z,x,atol=1.e-12)
                diff=endpoints(m.costs(z)-m.costs(x),edges)
                self.assertLessEqual(diff.max(),1.e-10)
                u=rng.uniform(-3.,10.,(120,d))
                z=plan.predict(u)
                self.assertTrue((np.diff(z,axis=1)>=-1.e-12).all())
                np.testing.assert_allclose(z,plan.portable(u),atol=1.e-12)
                self.assertTrue((z.max(1)<=u.max(1)+1.e-12).all())
                self.assertTrue((z.min(1)>=u.min(1)-1.e-12).all())

    def test_direct_fitting(self):
        rng=np.random.default_rng(38)
        n=42
        t=5.
        for it in range(32):
            base=rng.uniform(-2.,13.,(n,2))
            x=np.sort(base)[:,::-1]
            f=UniformBins(rng.random((n,101)))
            y=rng.uniform(-2.,10.,n)
            y[:4]=t
            w=rng.random(n)
            s=rng.uniform()
            m=Market(f,t,y,w,[0.,.73,1.][it%3])
            for simple in (False,True):
                _,plan,_=uncross(m,x,[0.,s,1.],simple)
                for band,q in enumerate([np.minimum(t,x),np.maximum(t,x)]):
                    def score(a):
                        val=q[:,1]+a*(q[:,0]-q[:,1])
                        return float(np.array([1.-s,s])@m.costs(val[:,None])[:,0])
                    optimum=min(score(0.),score(1.))
                    if not simple:
                        optimum=min(optimum,minimize_scalar(score,method="bounded",bounds=(0.,1.),
                                         options={"xatol":1.e-11}).fun)
                    self.assertLessEqual(score(plan.weights[band,0,1]),optimum+1.e-10)

    def test_order_requires_all_pairs(self):
        # An adjacent sweep can leave an earlier pair crossing.
        x=np.array([[3.,2.,1.]])
        after=x.copy()
        after[:,0]=np.minimum(after[:,0],after[:,1])
        after[:,1]=np.minimum(after[:,1],after[:,2])
        self.assertTrue((np.diff(after)<0.).any())
        y=np.array([5.])
        m=Market(UniformBins(np.ones((1,101))),5.,y,[1.],1.)
        z,p,r=uncross(m,x,[0.,.2,.7,1.])
        np.testing.assert_allclose(z,3.)
        self.assertEqual(r["pairs"],3)
        self.assertRaises(ValueError,uncross,m,x,[0.,.7,.3,1.])
        self.assertRaises(ValueError,p.predict,x[:,:2])
        self.assertRaises(ValueError,Crossing(5.,np.full((2,3,3),1.1)).predict,x)

    def test_cutoff_and_unseen(self):
        x=np.array([[2.,1.],[6.,4.],[7.,6.]])
        y=np.array([2.,4.,4.])
        m=Market(UniformBins(np.ones((3,101))),5.,y,np.ones(3))
        for simple in (True,False):
            _,policy,report=uncross(m,np.sort(x),[0.,.3,1.],simple)
            self.assertEqual(report["crossings_per_row"],0)
            out=policy.predict(x)
            np.testing.assert_allclose(out[:,0],out[:,1])
            np.testing.assert_allclose(out[:,0],x.min(1) if simple else x.mean(1))
        # No fixed repair works label by label for the two individual positions.
        x=np.array([[4.,2.],[4.,2.]])
        z=policy.predict(x)
        self.assertTrue(z[0,0]<4. or z[1,1]>2.)

    def test_full_fit_and_replay(self):
        rng=np.random.default_rng(713)
        n=133
        x=rng.normal(size=(n,5))+4.
        y=rng.normal(size=n)+4.
        f=UniformBins(rng.random((n,101)))
        args=(x[:,:2],x[:,2:4],x[:,-1])
        plan,report,checks=train(*args,5.,np.ones(n),y,f,budget=6,maxiter=10)
        vals,maps=plan.predict(*args,True)
        self.assertEqual(len(vals),5)
        self.assertEqual(len(report),2)
        self.assertEqual(len(checks),3)
        self.assertEqual(len(list(plan.audit(maps,y))),3)
        for g in plan.gates.values():
            np.testing.assert_allclose(g.predict(maps["raw"]),g.portable(maps["raw"]),atol=1.e-10)

    def test_empty_pure_high_crossing(self):
        # Only the first service prices low errors. Its correct estimate
        # must survive even when all crossed rows have zero weight at s=1.
        x=np.array([[4.,2.],[5.,5.]])
        m=Market(UniformBins(np.ones((2,101))),5.,x[:,0],[1.,1.],1.)
        for simple in (False,True):
            z,_,_=uncross(m,x,[0.,1.,1.],simple)
            np.testing.assert_array_equal(z[:,0],x[:,0])
            np.testing.assert_array_equal(z[:,1],x[:,0])


if __name__=="__main__":
    unittest.main()
