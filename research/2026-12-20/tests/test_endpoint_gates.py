import unittest

import numpy as np

from experiments.cut_gates import weighted
from experiments.endpoint_gates import GUARANTEED,MODES,run
from experiments.ramp_gates import Prices,fit


class EndpointAblation(unittest.TestCase):
    def test_preserve_and_match(self):
        rng = np.random.default_rng(813)
        p = Prices(.2,.8)
        for n in (2,15,51):
            y = rng.normal(size=n)
            m = rng.exponential(size=n)
            a,b = rng.normal(size=(2,n,9))
            cost = p(y)*m[:,None]
            for mode in MODES:
                x,t,steps = run(mode,p,a,b,y,m)
                self.assertEqual(len(steps),36)
                self.assertTrue((np.diff(t,axis=1)>=0).all())
                if mode in GUARANTEED:
                    excess = (cost*(np.abs(x-y[:,None])-np.abs(a-y[:,None]))).sum(0)
                    self.assertTrue((excess<1.e-9).all())
                if mode in ("P73","common_right"):
                    rule = fit(a,y,p,m) if mode=="P73" else weighted(a,y,p(y),m)
                    np.testing.assert_array_equal(rule.predict(a),x)
                    np.testing.assert_array_equal(rule.predict(b),t)

    def test_unseen_crossings(self):
        p = Prices(0.,1.,2)
        a = [[1.,2.],[.1,.3]]
        for mode in MODES:
            _,v,_ = run(mode,p,a,[[1.,0.]],[1.,2.],[1.,1.])
            np.testing.assert_array_equal(v,[[1.,1.]] if mode=="upper_first" else [[0.,0.]])

    def test_conflict(self):
        p = Prices(.2,.8,2)
        a = [[0.,-1.],[2.,1.]]
        y = [0.,1.]
        w = [1.5,1.]
        for name in MODES:
            out,_,_ = run(name,p,a,a,y,w)
            if name=="cut_first_endpoints":
                np.testing.assert_allclose(out,[[0.,0.],[1.,1.]])
            if name=="binary":
                np.testing.assert_allclose(out,[[0.,0.],[2.,2.]])
