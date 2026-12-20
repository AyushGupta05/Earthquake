import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.ird_probe import predict
from experiments.probe import probe_size
from experiments.projection import UniformBins
from experiments.quantile_rule import ceiling
from experiments.transfer import LOW


class ProbeTransferTests(unittest.TestCase):
    def test_bounds_and_both_directions(self):
        rng=np.random.default_rng(310)
        x=rng.normal(size=(220,4))
        p=rng.exponential(size=(220,101))
        q=rng.exponential(size=p.shape)
        y=rng.uniform(4.,14.,len(x))
        c,s=slice(0,160),slice(160,None)
        with threadpool_limits(limits=1):
            for sign,t in ((1,9.1),(-1,11.2)):
                r=p[:,::sign]
                pooled=q[:,::sign]
                m=y if sign==1 else 18.-y
                outputs=predict(x[c],m[c],x[s],r[c],r[s],pooled[c],pooled[s],t)
                base=outputs["reference"]
                self.assertTrue({"P16","P15","single_rank","pooled_median"}<=set(outputs))
                for a in outputs.values():
                    self.assertTrue(np.all((a>=base)&(a<=ceiling(base,t,False))))
                    high=m[s]>=t
                    np.testing.assert_allclose(abs(a[high]-m[s][high])-abs(base[high]-m[s][high]),
                                               base[high]-a[high],atol=1.e-12)

    def test_nonseismic_probe_does_not_protect_m4(self):
        f=UniformBins(np.ones((3,101)),LOW)
        r=np.array([3.8,4.,5.])
        d=probe_size(f,r,5.,alert=False)
        np.testing.assert_allclose(d,(5.-r)*.95)
        self.assertLess(probe_size(f,r,5.)[0],.15)
        self.assertEqual(probe_size(f,r,5.)[2],0.)
