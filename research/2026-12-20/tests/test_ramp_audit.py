import unittest

import numpy as np

from experiments.ramp_audit import apply,audit,library,select
from experiments.ramp_gates import Prices


class Menu(unittest.TestCase):
    def test_offsets(self):
        y = np.arange(4)
        x = np.stack((y-2.,np.zeros(4)),axis=1)
        w = np.array([[1,0],[1,1],[0,1],[2,8]])
        p = select(x[:,:,None],y,w)
        self.assertEqual(p,[(0,2.),(0,3.)])
        np.testing.assert_array_equal(apply(x[:,:,None],p),np.column_stack([y,[3]*4]))

    def test_no_test_effect(self):
        rng = np.random.default_rng(36780)
        p = Prices(-.1,1.)
        def make(n):
            q = [rng.exponential(size=(n,25)) for _ in range(2)]
            return library(q,-.55,p,(rng.normal(size=n),))
        args = p,{},make(31),make(22),rng.normal(size=31),rng.uniform(size=31)
        a = audit(*args,rng.normal(size=22))
        b = audit(*args,np.ones(22)*8.)
        self.assertEqual(len(a),24)
        for x,y in zip(a,b):
            if x["split"]=="design":
                self.assertEqual(x,y)
                if x["method"] in ("P73","cut"):
                    self.assertTrue(x["all_prices"])
            self.assertEqual(x["max_cut"],y["max_cut"])

    def test_continuous_tilt(self):
        price = Prices(.1,1.8)
        a,b = library([np.eye(3)],0.,price)
        np.testing.assert_allclose(b[:,0],[.05,.15,.25])
        np.testing.assert_allclose(b,a["tilted"][:,:,0])
        self.assertEqual(a["quantile"].shape,(3,9,4))
