import unittest
from itertools import product

import numpy as np

from experiments.useful_vote import learn
from experiments.vote_curve import bounds,curve,worst,quantify


class TestVoteStress(unittest.TestCase):
    def test_extreme_deletions(self):
        rng = np.random.default_rng(225)
        for n in (1,4,80):
            seq = rng.integers(4,size=n)
            p,e,y = rng.random((n,3)),rng.random((n,3)),rng.random(n)
            w = rng.uniform(1.,5.,n)
            values = []
            for drop in [-1,*np.unique(seq)]:
                keep = seq!=drop
                values.append(learn(y[keep],w[keep],np.ones(keep.sum()),p[keep],e[keep],
                                 .25)["common"] if keep.any() else 0.)
            stats = bounds(seq,y,w,p,e,.25)
            np.testing.assert_allclose([stats["coefficient"],stats["min_delete"],stats["max_delete"]],
                            [values[0],min(values),max(values)],atol=1.e-10)

    def test_joint_corners(self):
        rng = np.random.default_rng(9021)
        for i in range(12):
            y,u,v = rng.integers(9,size=(3,60))
            k = rng.integers(3+i%3,size=len(y))
            curves = [curve(y[k==j],u[k==j],v[k==j],len(y)) for j in range(5)]
            lo,hi = np.sort(rng.random((2,5)),axis=0)
            def direct(z):
                return (abs(y-u-np.array(z)[k]*(v-u))-abs(y-u)).mean()
            self.assertAlmostEqual(worst(curves,lo,hi),max(map(direct,product(*zip(lo,hi)))))
            if i==0:
                with self.assertRaises(ValueError):
                    worst(curves,hi,lo)

    def test_budget(self):
        x = np.array([0.])
        curves = [curve(x,x,x+1.,1)]
        r = quantify(curves,[.5],-.5,True)
        self.assertAlmostEqual(r["nominal"],-1./6.)
        self.assertAlmostEqual(r["g_radius"],1./6.)
        self.assertAlmostEqual(r["cost_factor"],2.)
        self.assertAlmostEqual(r["share_radius"],np.sqrt(2.)/(1.+np.sqrt(2.))-.5)
        r = quantify(curves,[.5],-.2,False)
        self.assertTrue(np.isnan(r["g_radius"]))
