import unittest

import torch
from experiments.bin_repair import exportable


class BoundaryTest(unittest.TestCase):
    def test_flat_saturated_float32_sum(self):
        eps = torch.finfo(torch.float32).eps
        p = torch.zeros(6,101)
        p[4,12] = 2.**-26
        p[5,12] = -1.e-8
        left = 1.+eps*torch.tensor([9.,16.,17.,8.,9.,9.])
        end = left.clone()
        end[3] += eps
        actual = exportable(p,left,end)
        expected = torch.zeros_like(p[:2])
        expected[:,0] = 1.
        self.assertTrue(torch.equal(actual[:2],expected))
        self.assertTrue(actual[2:].isnan().all())
        self.assertTrue(exportable(p.double(),left.double(),end.double()).isnan().all())

    def test_real_tail_endpoints_and_rounding(self):
        p = torch.zeros(5,101)
        p[2,:] = 2.**-25
        p[3,20] = 2.**-24
        p[4,0] = .12
        left = torch.tensor([1.,0.,.45,.7,.2])
        end = left+p.sum(1)
        fixed = exportable(p,left,end)
        self.assertEqual(fixed[0,0],1.)
        self.assertEqual(fixed[1,-1],1.)
        torch.testing.assert_close(fixed[2,[0,-1]],torch.tensor([.45,.55]),atol=5.e-6,rtol=0.)
        self.assertTrue((fixed.half().float().sum(1)>0).all())
        self.assertTrue(torch.equal(fixed[3:],p[3:]))
        self.assertFalse(p[0].any())

    def test_nonfinite_and_incompatible_cdf_still_fail(self):
        p = torch.zeros(3,101)
        p[1,12] = float("nan")
        left = torch.tensor([0.,0.,float("inf")])
        right = torch.tensor([1.,.5,0.])
        self.assertTrue((~exportable(p,left,right).isfinite().all(1)).all())
        with self.assertRaises(ValueError):
            exportable(p,left[:1],right)

    def test_normal_histograms_are_bitwise_unchanged(self):
        p = torch.rand((52,101))
        p /= p.sum(1,keepdim=True)
        result = exportable(p,torch.zeros(52),torch.ones(52))
        self.assertTrue(torch.equal(result,p))
class GridTest(unittest.TestCase):
    def test_full_grid_lookup_with_price_cache(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        import numpy as np
        import pandas as pd
        from experiments.grid import HEADS, audit
        y = np.array([3., 6.])
        with TemporaryDirectory() as work:
            root = Path(work)
            z = root/"ceed_local"
            (z/"prices").mkdir(parents=True)
            np.savez(z/"prices"/"f0_s1.npz", ix=np.arange(2))
            prob = np.full((2, 3, 101), 1./101, dtype="f4")
            for h in HEADS:
                np.save(z/(h+"_identity.npy"), prob)
            (z/"mix").mkdir()
            np.savez(z/"mix"/"f0_s219.npz", idx=np.arange(2), pmf=prob)
            with patch("experiments.grid.metadata",
                       return_value=(y, np.zeros(2, int), None, None)):
                audit("ceed_local", root, root)
            table = pd.read_csv(root/"grid_ceed_local.csv")
            self.assertEqual(len(table), 3*(len(HEADS)+1))

    def test_only_neural_seed_exports(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from experiments.grid import forecast_paths
        with TemporaryDirectory() as work:
            root = Path(work)
            names = ["mix", "eqgr", "mixgr", "eqdgr", "mixdgr", "prices", "disjoint"]
            paths = [root/"ceed_local"/h/"f1_s219.npz" for h in names]
            static = root/"ceed_ordered"/"f1_s219.npz"
            for p in paths+[static]:
                p.parent.mkdir(parents=True)
                p.touch()
            self.assertCountEqual(forecast_paths(root, "ceed_local"), paths[:5]+[static])
            self.assertEqual(list(forecast_paths(root, "ceed")), [static])

    def test_boundary_screen_and_errors(self):
        import numpy as np
        from experiments.grid import inspect
        x=np.zeros((4,3,101),dtype=np.float16)
        x[0,:,0]=1.
        x[1,:,-1]=1.
        x[2,:,[0,-1]]=.5
        x[3,:,1]=2.**-24
        mass,edge=inspect(x,batch=2)
        np.testing.assert_equal(mass[:3],np.ones((3,3)))
        np.testing.assert_equal(edge[:,0],[True,True,True,False])
        for val in (0.,float("nan"),-1.):
            x[0,1,0]=val
            with self.assertRaises(ValueError):
                inspect(x)
