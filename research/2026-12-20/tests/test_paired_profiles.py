import itertools
import unittest

import numpy as np

from experiments.exposure import dense_pair
from experiments.metrics import jackknife
from experiments.paired import resample as raw
from experiments.paired_profiles import comparisons,crossed,resample,shifts


class ProfilePairs(unittest.TestCase):
    def test_independent_multiplier_products(self):
        seq=np.array([0,0,1,2,2,2,2])
        sta=np.array([0,1,1,1,0,0,0])
        val=np.array([2.,1.,-.5,7.,0.,-.5,4.])
        x=crossed(val,seq,sta,dense_pair(seq,sta))
        sample=[]
        for v in itertools.product([0.,2.],repeat=5):
            u=np.array(v)
            sample.append(np.mean(u[seq]*u[sta+3]*(val-val.mean())))
        self.assertAlmostEqual(np.std(sample),x["se_product"])
        self.assertAlmostEqual(x["se_product"]**2-x["variance_union"],
                               2.*x["se_intersection"]**2)

    def test_exact_bootstrap_replay(self):
        rng=np.random.default_rng(444)
        data=rng.normal(size=(120,4))
        groups=rng.integers(23,size=len(data))
        _,inv,n=np.unique(groups,return_inverse=True,return_counts=True)
        sums=np.column_stack([np.bincount(inv,weights=v) for v in data.T])
        np.testing.assert_allclose(resample(sums,n,253,103),raw(data,groups,253,103),atol=1.e-12)
        with self.assertRaises(ValueError):
            resample(sums,n*0,253,103)

    def test_measures(self):
        rng=np.random.default_rng(577)
        n=120
        events=np.arange(n)//3
        seq=events//2
        y=rng.uniform(3.,6.,40)[events]
        a,b=rng.normal(size=(2,n,3))
        pts={"mix":y[:,None]+a,"alternate":y[:,None]+b,"half":y[:,None]+a/2}
        ctx=dict(y=y,ev=events,seq=seq,station=np.arange(n)%5,keep=events>0,high=y>=5.)
        stats=list(comparisons("tiny",ctx,pts,["half"],["mix","alternate"],(100,100)))
        self.assertEqual(len(stats),12)
        for d in stats:
            if d["reference"]!="mix":
                continue
            j=(1,3,5).index(d["seconds"])
            ids=y>=5. if d["endpoint"]=="high" else y>0
            vals=-.5*abs(a[ids,j])
            self.assertAlmostEqual(d["delta"],vals.mean())
            self.assertAlmostEqual(d["se"],jackknife(vals,seq[ids])["se"])
            self.assertLess(d["boot_upper"],0.)
        stress,cuts=shifts("tiny",ctx,pts,["half"],5.)
        self.assertEqual(len(stress),21)
        self.assertTrue(cuts[cuts.cutoff==6.].event_delta.isna().all())
        self.assertTrue((stress[stress.radius==0.].worst_high<0.).all())


if __name__=="__main__":
    unittest.main()
