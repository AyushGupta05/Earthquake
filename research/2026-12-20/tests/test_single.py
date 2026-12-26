import unittest
import numpy as np
from threadpoolctl import threadpool_limits

from experiments.direction_path import build
from experiments.projection import UniformBins
from experiments.quantile_rule import ceiling
from experiments.single_probe import learn
from experiments.spectral import NAMES


class SingleTest(unittest.TestCase):
    def test_segment_cost(self):
        rng=np.random.default_rng(8126)
        for i in range(60):
            r=rng.integers(0,5,100)/2.
            y=rng.integers(0,16,100)/4.
            y[0]=3.5
            a=r+rng.integers(0,4,len(r))/3.
            if i==0:
                a=r.copy()
            q=build(y,r,a,3.)
            diff=abs(y-r)
            for v in rng.random(10):
                cost=np.mean(abs(r+v*(a-r)-y)-diff)
                self.assertAlmostEqual(np.interp(v,q.scale,q.price),cost)
                s,t=q.match(cost)
                self.assertGreaterEqual(s+1.e-9,v)
                d=abs(r+s*(a-r)-y)-diff
                self.assertAlmostEqual(d[y>=3.].mean(),t,places=10)
                self.assertLessEqual(d.mean(),cost+1.e-10)
            self.assertTrue(np.isnan(q.match(q.price.min()-.01)[0]))
        with self.assertRaises(ValueError):
            build(y,r,r-.1,3.)

    def test_single_record(self):
        rng=np.random.default_rng(370)
        n=410
        p=rng.uniform(size=(n,101))
        f=UniformBins(p)
        r=f.quantile(.5)
        spec=rng.normal(size=(n,len(NAMES)))
        sta=rng.normal(size=(n,4))
        y=r+rng.normal(size=n)
        with threadpool_limits(limits=1):
            model=learn(f,r,7,spec,sta,y,np.ones(n))
            batch=model.forecast(f,r,spec,sta)[0]
            one=model.forecast(UniformBins(p[:1]),r[:1],spec[:1],sta[:1])[0]
        self.assertEqual(len(batch),15)
        for name,a in batch.items():
            self.assertAlmostEqual(one[name][0],a[0],places=11)
            if name.endswith("_unprotected"):
                continue
            self.assertTrue((a>=r).all())
            self.assertTrue((a<=ceiling(r,7)+1.e-10).all())


if __name__=="__main__":
    unittest.main()
