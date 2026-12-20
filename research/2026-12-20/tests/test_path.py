import unittest

import numpy as np
import torch

from experiments.path_response import PathHead, PathOutput, VARIANTS, distance_targets


class PathTests(unittest.TestCase):
    def test_bounded_odds_and_gradients(self):
        torch.manual_seed(4)
        features = torch.randn(27,7)
        a = torch.linspace(-13,-3,27)
        for mode in VARIANTS:
            head = PathHead(7,torch.zeros(101),mode)
            dur = torch.arange(27)%3
            lower = head(features,a,dur)
            higher = head(features,a+.7,dur)
            if mode!="wide":
                self.assertLessEqual(float(lower.offsets.detach().abs().max()),1.)
                d = (higher.logp-lower.logp).diff()
                self.assertGreaterEqual(float(d.detach().min()),-2.e-4)
            probabilities = lower.p.sum(1)
            torch.testing.assert_close(probabilities,torch.ones_like(probabilities))
            label = (torch.arange(27)%6)-1
            loss = lower.losses(torch.full((27,),5.),label,mode).sum()
            loss.backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters()))

    def test_necessity_of_span_bound_for_universal_order(self):
        # Equal mass at +/- 1.2 sd bends the marginal log-density upward at zero.
        bins = torch.tensor([-.1,.1])
        def diff(span):
            x = PathOutput(bins,torch.zeros(2,2),bins.expand(2,-1),
                           torch.ones(2,1),bins,torch.zeros(2,2),
                           torch.tensor([[-span/2,span/2]]).expand(2,-1))
            return float(x.logp.diff(dim=1).diff(dim=0).item())
        self.assertGreater(diff(2.),0.)
        self.assertLess(diff(2.4),0.)

    def test_distance_cuts_only_see_training(self):
        a = np.arange(25,dtype=float)
        a[0]=np.nan
        ix = np.arange(20)
        ids,cuts = distance_targets(a,ix)
        a[20:] = 1.e8
        ids2,cuts2 = distance_targets(a,ix)
        np.testing.assert_array_equal(ids[ix],ids2[ix])
        np.testing.assert_array_equal(cuts,cuts2)
        self.assertEqual(ids[0],-1)


if __name__=="__main__":
    unittest.main()
