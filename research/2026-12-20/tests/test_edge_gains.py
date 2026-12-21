import unittest
import numpy as np

from experiments.edge_gains import RULES, gaps, gains
from experiments.predictable_gains import Design
from experiments.projection import UniformBins


class GroupGains(unittest.TestCase):
    def test_identical_controls(self):
        rng = np.random.default_rng(401)
        n = 87
        y = rng.normal(4., 4., n)
        q = rng.uniform(0., 9., (n, 11))
        w = rng.uniform(.1, 2., n)
        labels = rng.integers(0,13,n)
        f = UniformBins(rng.uniform(size=(n, 101)))
        design = Design.from_bins(f, q, y, 5.)
        z, stats = gains(design.expected,q,y,5.,labels,w,[155,1])
        ctrl,_ = design.apply(q,y,5.,labels,w,[155,1])
        for name, key in (("direct","direct"), ("supplied","model"),
                          ("plugin","plugin"), ("half","half")):
            np.testing.assert_allclose(z[name],ctrl[key],atol=1.e-12)
        self.assertEqual(set(z), set(RULES))
        self.assertTrue(all((v[:,0]==0.).all() for v in z.values()))
        self.assertEqual(len(stats),14)
        for row in stats:
            if row["variant"]!="unguarded":
                self.assertLess(row["max_gap"],1.e-9)
        cap = gaps(q,w,labels)
        i,j = np.triu_indices(q.shape[1],1)
        d = w[:,None]*np.abs(q[:,j]-q[:,i])
        truth = np.max([d[labels==k].sum(0) for k in np.unique(labels)],axis=0)
        np.testing.assert_allclose(cap,truth,atol=1.e-12)

    def test_empty_high(self):
        q = np.array([[0.,1.,4.],[1.,2.,3.]])
        h = np.zeros((2,2,3))
        z,_ = gains(h,q,[1.,2.],6.,[1,1],[3,1],7)
        for a in z.values():
            np.testing.assert_array_equal(a[1],0.)
        with self.assertRaises(ValueError):
            gains(h,q*3.,[1.,2.],6.,[1,1],[3,1],7)
