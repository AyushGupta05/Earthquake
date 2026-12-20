import unittest
import numpy as np

from experiments.site_diffusion import reversible,gap,mapping,corrections,variants
from experiments.site_audit import analyze


class DiffusionTests(unittest.TestCase):
    def test_conservation_and_label_independence(self):
        rng=np.random.default_rng(42)
        for n in (1,8,90,200):
            ev=rng.integers(0,6,n)*3
            p,w=rng.normal(size=n),rng.uniform(.1,8.,n)
            d=reversible(ev,p,w)
            for value in np.unique(ev):
                ids=ev==value
                a=p[ids]
                want=np.sum((a[None,:]-a[:,None]).clip(-.35,.35)*w[ids],axis=1)/w[ids].sum()
                np.testing.assert_allclose(d[ids],want,atol=1.e-11)
                q=a+d[ids]
                self.assertAlmostEqual(w[ids]@d[ids],0.,places=10)
                for z in np.r_[a,q,50.,-50.]:
                    self.assertLessEqual(w[ids]@(abs(q-z)-abs(a-z)),1.e-10)
            self.assertLess(gap(ev,p+reversible(ev,p,np.ones(n)),p)[1].max(),1.e-10)

    def test_gap(self):
        rng=np.random.default_rng(23)
        for n in [5,100,1400]:
            ev=rng.integers(12,24,n)
            p,q=rng.normal(size=(2,n))
            size,value,delta=gap(ev,p,q)
            self.assertGreaterEqual((value-delta).min(),-1.e-12)
            for i,e in enumerate(np.unique(ev)):
                use=ev==e
                r,a=q[use],p[use]
                self.assertEqual(len(r),size[i])
                z=np.r_[r,a,50.,-50.]
                worst=np.max(np.mean(abs(a[:,None]-z)-abs(r[:,None]-z),axis=0))
                self.assertAlmostEqual(value[i],worst,places=10)
            ctx={"ev":ev,"y":ev.astype(float)}
            rows=list(analyze(ctx,p,q,"toy"))
            self.assertEqual(rows[0]["records"],n)

    def test_offsets(self):
        keys=np.array([1,3,1,4])
        w=np.array([1.,2.,1.,4.])
        v=np.array([.1,.2,-.3,.05])
        o=mapping(keys,w,v,ridge=1.)
        d,seen=o.predict([1,2,3,4,5])
        np.testing.assert_allclose(d,[-.05,0.,.1,1./30,0.])
        np.testing.assert_array_equal(seen,[True,False,True,True,False])
        e=np.array([3,3,3,7])
        codes={k:keys for k in ("site","instrument","metadata")}
        def calc(y):
            return corrections(np.arange(3),np.array([0,3]),codes,w[:3],e,v[:3],y,True)[0]
        a=calc(np.zeros(3))
        b=calc(np.ones(3))
        np.testing.assert_array_equal(a["site"],b["site"])
        self.assertNotEqual(a["label"][0],b["label"][0])
        self.assertEqual(a["site"][1],0.)
        self.assertEqual(len(variants("P43",v[:2],v[:2],0.,a,True)),10)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            reversible(np.array([1,1]),[0.,1.],[-1.,2.])
        with self.assertRaises(ValueError):
            gap(np.array([1.,1.]),[0.,1.],[0.,2.])
        with self.assertRaises(ValueError):
            reversible([1,1],[1.,np.nan],[1.,2.])


if __name__=="__main__":
    unittest.main()
