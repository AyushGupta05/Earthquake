import unittest

import numpy as np

from experiments.ird_fit import signature
from experiments.ird_split import split,indices
from experiments.ird_score import rules,select,clipped
from experiments.projection import UniformBins
from experiments.transfer import LOW


class SplitTest(unittest.TestCase):
    def test_keeps_duplicated_inputs_and_excludes_validation_labels(self):
        x=np.tile(np.arange(101)[:,None],(3,2))
        y=np.arange(len(x),dtype=float)
        fold,group=split(x)
        self.assertTrue((fold[:101]==fold[-101:]).all())
        tr,va,te=indices(fold,2)
        for first,second in ((tr,va),(tr,te),(va,te)):
            self.assertFalse(set(group[first])&set(group[second]))
        key=signature(x,y,tr,va,te,37,2)
        y[va]=y[te[0]]
        y[te]=-1.
        self.assertEqual(key,signature(x,y,tr,va,te,37,2))
        y[tr]+=1.
        self.assertNotEqual(key,signature(x,y,tr,va,te,37,2))

    def test_protected_policy_bounds(self):
        rng=np.random.default_rng(3721)
        z=np.zeros((50,101))
        z[:,32]=1
        p=rng.random(z.shape)
        r=UniformBins(z,LOW).quantile(.5)
        f=UniformBins(p,LOW)
        x=clipped(f,r,8.)
        self.assertTrue((x>=r[:,None]).all() and (x<8.).all())
        self.assertEqual(select(r,np.zeros(len(r)),f,8.),-1)
        self.assertEqual(select(r,np.linspace(0.,8.,len(r)),f,8.),-1)
        tr,va,te=np.arange(30),np.arange(30,40),np.arange(40,50)
        acts=rules(z,p,z,8.,rng.uniform(4.,14.,30),rng.uniform(4.,14.,10),tr,va,te)
        for k in ("train_P10","cal_P10","cal_P8","tilt_cal","tilt_3"):
            self.assertTrue(((acts[k]>=r[te])&(acts[k]<8.)).all())
