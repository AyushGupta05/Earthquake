import unittest
import numpy as np

from experiments.ordered_audit import readout
from experiments.frontier import wmed
from experiments.paired import group_risk,resample
from experiments.projection import UniformBins


class PairedTests(unittest.TestCase):
    def test_critical_weight_ratio(self):
        g=np.array([1,1,7,8,8])
        d=np.array([-2.,1.,-3.,-.5,2.])
        s=group_risk(d,g)
        self.assertEqual(s["n_groups"],3)
        self.assertAlmostEqual(s["weight_ratio"],4./1.5)
        for mul in [.9,1.,1.1]:
            diff=np.sum(d*np.where(g==8,s["weight_ratio"]*mul,1.))
            self.assertAlmostEqual(diff,(mul-1.)*4.)
        self.assertTrue(np.isinf(group_risk(-abs(d),g)["weight_ratio"]))

    def test_cluster_resampling_matches_individual_draws(self):
        g=np.array([0,1,0,2,1,2,2])
        x=np.arange(14,dtype=float).reshape(-1,2)
        out=resample(x,g,47,12)
        picks=np.random.default_rng(12).integers(3,size=(47,3))
        raw=np.stack([np.concatenate([x[g==b] for b in row]).mean(0) for row in picks])
        np.testing.assert_allclose(raw,out,rtol=1e-12)

    def test_fixed_blend(self):
        rng = np.random.default_rng(910)
        f = UniformBins(rng.uniform(size=(8,101)))
        r = rng.uniform(1,7,size=8)
        grid = wmed(f,5.,[1.,2.,3.])
        np.testing.assert_allclose(readout(r,f,5.),.5*(r+grid[:,2]))
        np.testing.assert_allclose(readout(r,f,5.,1.),.5*(r+f.quantile(.5)))


if __name__=="__main__":
    unittest.main()
